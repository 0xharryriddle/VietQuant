/*
 * VietQuant app: hash-routed single page UI over the local JSON API (vietquant.app.server).
 * Vanilla ES2020, no network beyond same-origin fetch/EventSource. Dashboards come from
 * window.VietQuantDashboard.mount (dashboard.js) and are destroyed whenever a page unmounts.
 * Design rules: docs/design.md. Loaded synchronously in <head> so the theme is set before paint.
 */
(() => {
'use strict';

// ---------------------------------------------------------------- theme (before first paint)
const THEME_KEY = 'vq.theme.v1';
const themePref = () => { try { return localStorage.getItem(THEME_KEY) || 'system'; } catch { return 'system'; } };
function applyTheme(pref) {
  const root = document.documentElement;
  root.classList.add('theme-switching');
  if (pref === 'light' || pref === 'dark') root.dataset.theme = pref; else delete root.dataset.theme;
  requestAnimationFrame(() => requestAnimationFrame(() => root.classList.remove('theme-switching')));
}
applyTheme(themePref());

// ---------------------------------------------------------------- helpers
const clone = (v) => JSON.parse(JSON.stringify(v));
const isMac = /Mac|iPhone|iPad/.test(navigator.platform || '');
const MOD = isMac ? '\u2318' : 'Ctrl';
const MINUS = '\u2212';

function h(tag, attrs, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k === 'value' || k === 'checked') node[k] = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}
const SVGNS = 'http://www.w3.org/2000/svg';
function svg(tag, attrs, ...kids) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  for (const kid of kids) if (kid != null) node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return node;
}
const ICONS = {
  check: 'M4 12.5l5 5L20 6.5',
  alert: 'M12 8v5M12 16.5v.5M10.3 3.9 2.6 17.5A2 2 0 0 0 4.3 20.5h15.4a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z',
  info: 'M12 11v6M12 7.5v.5M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z',
  stale: 'M12 7v5l3 2M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z',
  stop: 'M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM9 9h6v6H9z',
};
const icon = (name) => svg('svg', { class: 'ic', viewBox: '0 0 24 24', 'aria-hidden': 'true' }, svg('path', { d: ICONS[name] }));
const getPath = (o, p) => p.split('.').reduce((a, k) => (a == null ? undefined : a[k]), o);
function setPath(o, p, v) {
  const ks = p.split('.');
  let a = o;
  for (const k of ks.slice(0, -1)) {
    if (a[k] == null || typeof a[k] !== 'object') a[k] = {};
    a = a[k];
  }
  if (v === undefined) delete a[ks[ks.length - 1]];
  else a[ks[ks.length - 1]] = v;
}

// ---------------------------------------------------------------- number and time formatting
const NF = new Map();
const nf = (d) => { if (!NF.has(d)) NF.set(d, new Intl.NumberFormat('en-US', { minimumFractionDigits: d, maximumFractionDigits: d })); return NF.get(d); };
const fmtNum = (v, d = 0) => (v == null || !Number.isFinite(Number(v)) ? 'n/a' : (Number(v) < 0 ? MINUS : '') + nf(d).format(Math.abs(Number(v))));
const fmtInt = (v) => fmtNum(v, 0);
const fmtPct = (v, d = 2) => (v == null || !Number.isFinite(v) ? 'n/a' : fmtNum(v * 100, d) + '%');
const fmtVal = (v) => (typeof v === 'number' ? (Number.isInteger(v) ? fmtInt(v) : String(v).replace('-', MINUS)) : Array.isArray(v) ? v.join(', ') : String(v));
function fmtMetric(m) {
  const v = m && m.value;
  if (v == null || !Number.isFinite(v)) return 'n/a';
  switch (m.format) {
    case 'pct': return fmtPct(v);
    case 'int': case 'periods': return fmtInt(v);
    case 'bps': return fmtNum(v, 2) + '\u00a0bp';
    case 'money': return fmtNum(v, 2);
    default: return Math.abs(v) >= 1e4 ? fmtNum(v, 0) : fmtNum(v, Math.abs(v) < 1 ? 3 : 2);
  }
}
const fmtBytes = (n) => (n < 1024 ? n + '\u00a0B' : n < 1048576 ? fmtNum(n / 1024, 1) + '\u00a0KB' : fmtNum(n / 1048576, 1) + '\u00a0MB');
const fmtSecs = (ms) => (ms < 10000 ? fmtNum(ms / 1000, 1) : fmtInt(ms / 1000)) + '\u00a0s';
const fmtClock = (ts) => new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit' }).format(ts);
function ago(ts) {
  const s = Math.max(0, (Date.now() - ts) / 1000);
  if (s < 60) return 'Just now';
  if (s < 3600) return Math.floor(s / 60) + '\u00a0min ago';
  if (s < 86400) return Math.floor(s / 3600) + '\u00a0h ago';
  return new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short', year: 'numeric' }).format(ts);
}
const plural = (n, one, many = one + 's') => `${fmtInt(n)} ${n === 1 ? one : many}`;
const humanize = (key) => { const s = String(key).replace(/_/g, ' '); return s.charAt(0).toUpperCase() + s.slice(1); };

function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = h('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = h('textarea', { 'aria-hidden': 'true', value: text });
    document.body.append(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    if (!ok) throw new Error('Copying is not available in this browser. Download the configuration instead.');
  }
}

// ---------------------------------------------------------------- vocabulary (labels in the user's words)
const STRATEGY_NAMES = {
  sma_crossover: 'SMA crossover', xs_momentum: 'Cross-sectional momentum', zscore_reversion: 'Z-score mean reversion',
  inverse_volatility: 'Inverse volatility', buy_and_hold: 'Buy and hold', optimized_portfolio: 'Optimised portfolio', ml_signal: 'ML signal',
};
const stratLabel = (n) => STRATEGY_NAMES[n] || humanize(n || 'strategy');
/** key -> [label, unit, help] */
const PARAMS = {
  fast: ['Fast window', 'bars'], slow: ['Slow window', 'bars'], window: ['Window', 'bars'], lookback: ['Lookback', 'bars'],
  skip: ['Skip', 'bars', 'Most recent bars left out of the lookback.'], horizon: ['Horizon', 'bars'], rebalance_every: ['Rebalance every', 'bars'],
  top: ['Long the top', 'symbols'], bottom: ['Short the bottom', 'symbols'], gross: ['Gross exposure', '\u00d7 equity'],
  entry: ['Entry z-score'], exit: ['Exit z-score'], long_only: ['Long only'], symbols: ['Symbols', null, 'Comma separated. Empty means all symbols.'],
  weights: ['Weights', null, 'Comma separated, in symbol order. Empty means equal weights.'], threshold: ['Threshold'], mode: ['Mode'],
  predictions: ['Predictions'], predictions_file: ['Predictions file'], optimizer: ['Optimiser'], covariance: ['Covariance estimator'],
  max_weight: ['Max weight'], max_gross: ['Max gross'], risk_aversion: ['Risk aversion'], ewma_lambda: ['EWMA decay \u03bb'], turnover_penalty: ['Turnover penalty'],
  gamma: ['Risk aversion \u03b3'], horizon_s: ['Horizon', 's'], order_size: ['Order size'], max_inventory: ['Max inventory'], refresh_s: ['Quote refresh', 's'],
  bps: ['Slippage', 'bps'], coefficient: ['Impact coefficient'], initial_price: ['Initial price'], levels: ['Book levels'],
  limit_rate: ['Limit order rate', '/\u00a0s'], limit_decay: ['Limit rate decay'], market_rate: ['Market order rate', '/\u00a0s'],
  hawkes_excitation: ['Hawkes excitation'], hawkes_decay: ['Hawkes decay'], cancel_rate: ['Cancel rate'], mean_order_size: ['Mean order size'],
  fair_value_vol: ['Fair-value volatility'], fair_value_reversion: ['Fair-value reversion'], fair_value_bias: ['Fair-value bias'],
};
const paramLabel = (k) => (PARAMS[k] ? PARAMS[k][0] : humanize(k));
const paramUnit = (k) => (PARAMS[k] ? PARAMS[k][1] : null);
const paramHelp = (k) => (PARAMS[k] ? PARAMS[k][2] : null);
const SLIPPAGE_NAMES = { none: 'None', fixed_bps: 'Fixed', sqrt_impact: 'Square-root impact' };
const BASELINE_NAMES = {
  buy_and_hold: 'buy and hold', sma_trend: 'SMA trend', twap: 'TWAP', equal_weight: 'equal weight', inverse_volatility: 'inverse volatility',
  avellaneda_stoikov: 'Avellaneda\u2013Stoikov', inventory_skew: 'inventory skew', fixed_spread: 'fixed spread', lsm: 'least-squares Monte Carlo',
};
/** Baseline names read mid-sentence; `start` capitalises them for a label. */
function baselineLabel(n, start = false) {
  const s = BASELINE_NAMES[n] || String(n).replace(/_/g, ' ');
  return start ? s.charAt(0).toUpperCase() + s.slice(1) : s;
}

// ---------------------------------------------------------------- toasts + live region
function announce(text) {
  const n = document.getElementById('announce');
  n.textContent = '';
  setTimeout(() => { n.textContent = text; }, 30);
}
function toast(message, kind = 'error') {
  const box = document.getElementById('toasts');
  const t = h('div', { class: 'toast ' + kind, role: kind === 'error' ? 'alert' : 'status' },
    icon(kind === 'error' ? 'alert' : 'info'), h('span', { text: message }),
    h('button', { type: 'button', 'aria-label': 'Dismiss', onclick: () => t.remove() }, '\u00d7'));
  box.append(t);
  while (box.children.length > 3) box.firstChild.remove();
  setTimeout(() => t.remove(), kind === 'error' ? 10000 : 4000);
}

// ---------------------------------------------------------------- API
class ApiError extends Error {
  constructor(message, status, code) { super(message); this.status = status; this.code = code; }
}
async function api(path, { method = 'GET', body, type = 'application/json', signal } = {}) {
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: method === 'POST' ? { 'Content-Type': type, 'X-VietQuant': '1' } : {},
      body: body === undefined ? undefined : type === 'application/json' ? JSON.stringify(body) : body,
      signal,
    });
  } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw new ApiError('The VietQuant server is not responding. Check that `vietquant app` is still running in your terminal.', 0, 'network');
  }
  if (!res.ok) {
    let message = `The server answered ${res.status}.`, code = 'http';
    try { const j = await res.json(); message = j.error.message; code = j.error.code; } catch { /* non-JSON error */ }
    throw new ApiError(message, res.status, code);
  }
  return res;
}
const apiJson = async (path, opts) => (await api(path, opts)).json();

// ---------------------------------------------------------------- state
const S = { catalog: null, files: [], workspace: '', intent: null, pages: {} };
const LS_KEY = 'vq.recent.v1';
let history = [];
try { history = JSON.parse(localStorage.getItem(LS_KEY) || '[]').filter((e) => e && e.config); } catch { history = []; }
function persistHistory() {
  const slim = history.slice(0, 12).map(({ kind, title, config, at, headline, id }) => ({ kind, title, config, at, headline, id }));
  try { localStorage.setItem(LS_KEY, JSON.stringify(slim.filter((e) => JSON.stringify(e.config).length < 20000))); } catch { /* storage full or disabled */ }
}
function addHistory(kind, config, result, headline, title = config.title || kind) {
  const id = kind + ':' + JSON.stringify(config);
  history = history.filter((e) => e.id !== id);
  history.unshift({ id, kind, title, config: clone(config), at: Date.now(), headline, result });
  history = history.slice(0, 12);
  persistHistory();
}

// ---------------------------------------------------------------- form fields bound to a config object
/**
 * Fields write into the config object as the user types. Numbers are text inputs (inputmode) so the
 * browser locale never rewrites 0.7 as 0,7; they are checked when the field loses focus, and
 * `validate()` focuses the first invalid field before a run.
 */
function makeFields(getCfg, onChange = () => {}) {
  const checks = [];
  const errorBox = () => h('div', { class: 'err', hidden: true, 'aria-live': 'polite' });
  const showError = (inp, box, msg) => {
    if (msg) { inp.setAttribute('aria-invalid', 'true'); box.replaceChildren(icon('alert'), h('span', { text: msg })); box.hidden = false; }
    else { inp.removeAttribute('aria-invalid'); box.hidden = true; box.replaceChildren(); }
  };
  const labelNode = (label, optional) => h('span', { class: 'lab' }, label, optional ? h('span', { class: 'opt', text: ' (optional)' }) : null);
  const wrap = (label, ctl, { hint, wide, optional, err } = {}) => {
    const id = 'f' + Math.random().toString(36).slice(2, 9);
    const control = ctl.matches && ctl.matches('input,select,textarea') ? ctl : ctl.querySelector('input,select,textarea');
    if (control) control.id = id;
    const hintNode = hint ? h('span', { class: 'hint', id: id + '-h', text: hint }) : null;
    if (control && hintNode) control.setAttribute('aria-describedby', id + '-h');
    return h('div', { class: 'field' + (wide ? ' wide' : '') }, h('label', { for: id }, labelNode(label, optional)), ctl, err, hintNode);
  };
  function numCheck(raw, { kind, min, max, optional }) {
    if (raw === '') return optional ? null : 'Enter a value.';
    const v = Number(raw);
    if (!Number.isFinite(v) || !/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(raw)) return 'Enter a number, such as 0.5.';
    if (kind === 'int' && !Number.isInteger(v)) return `Enter a whole number${min != null && max != null ? ` from ${fmtInt(min)} to ${fmtInt(max)}` : ''}.`;
    if (min != null && max != null && (v < min || v > max)) return `Enter a ${kind === 'int' ? 'whole number' : 'number'} from ${fmtVal(min)} to ${fmtVal(max)}.`;
    if (min != null && v < min) return `Enter ${fmtVal(min)} or more.`;
    if (max != null && v > max) return `Enter ${fmtVal(max)} or less.`;
    return null;
  }
  return {
    validate() {
      for (let i = checks.length - 1; i >= 0; i--) if (!checks[i].el.isConnected) checks.splice(i, 1);
      let first = null;
      for (const c of checks) { if (!c.check(true) && !first) first = c.el; }
      return first;
    },
    /** kind: text | int | num | dec (kept as a string for exact decimals) | date | list */
    input(label, path, o = {}) {
      const { kind = 'text', min, max, unit, hint, optional, def, wide, onSet, placeholder } = o;
      const numeric = kind === 'int' || kind === 'num' || kind === 'dec';
      const enc = o.enc || (kind === 'list' ? (r) => r.split(/[\s,;]+/).filter(Boolean) : kind === 'date' ? (v) => v + 'T00:00:00Z' : null);
      const dec = o.dec || (kind === 'list' ? (v) => [].concat(v).join(', ') : kind === 'date' ? (v) => String(v).slice(0, 10) : null);
      const cur = getPath(getCfg(), path);
      const inp = h('input', {
        type: kind === 'date' ? 'date' : 'text', class: numeric ? 'num-in' : null,
        inputmode: kind === 'int' ? 'numeric' : numeric ? 'decimal' : null, autocomplete: 'off', spellcheck: 'false',
        placeholder: placeholder != null ? placeholder : def != null ? String(def) : null,
        value: cur == null ? '' : String(dec ? dec(cur) : cur),
      });
      const err = errorBox();
      const write = () => {
        const raw = inp.value.trim();
        if (numeric && numCheck(raw, { kind, min, max, optional: true })) return false;
        let val;
        if (raw === '') val = undefined;
        else if (enc) val = enc(raw);
        else if (kind === 'int' || kind === 'num') val = Number(raw);
        else val = raw;
        setPath(getCfg(), path, val);
        if (onSet) onSet(val);
        onChange();
        return true;
      };
      const check = (show) => {
        const raw = inp.value.trim();
        const msg = numeric ? numCheck(raw, { kind, min, max, optional }) : (!optional && raw === '' && kind !== 'date' ? 'Enter a value.' : null);
        if (show || inp.getAttribute('aria-invalid')) showError(inp, err, msg);
        return !msg;
      };
      inp.addEventListener('input', () => { write(); if (inp.getAttribute('aria-invalid')) check(true); });
      inp.addEventListener('blur', () => check(true));
      checks.push({ el: inp, check });
      let ctl = inp;
      if (unit) ctl = h('div', { class: 'unit-wrap' }, inp, h('span', { class: 'unit', 'aria-hidden': 'true', text: unit }));
      if (unit) inp.setAttribute('aria-label', `${label} (${unit})`);
      const help = hint || (optional && def != null && cur == null ? `Default ${fmtVal(def)}.` : null);
      return wrap(label, ctl, { hint: help, wide, optional, err });
    },
    select(label, path, options, { hint, wide, onSet } = {}) {
      const cur = getPath(getCfg(), path);
      const sel = h('select', {}, options.map(([v, l]) => h('option', { value: v, selected: String(cur ?? '') === String(v) }, l)));
      sel.addEventListener('change', () => {
        setPath(getCfg(), path, sel.value === '' ? undefined : sel.value);
        if (onSet) onSet(sel.value);
        onChange();
      });
      return wrap(label, sel, { hint, wide });
    },
    bool(label, path, { hint, wide, onSet } = {}) {
      return this.checkbox(label, !!getPath(getCfg(), path), (on) => { setPath(getCfg(), path, on || undefined); if (onSet) onSet(on); }, { hint, wide });
    },
    checkbox(label, checked, onSet, { hint, wide = true } = {}) {
      const cb = h('input', { type: 'checkbox', checked });
      cb.addEventListener('change', () => { onSet(cb.checked); onChange(); });
      return h('label', { class: 'field check' + (wide ? ' wide' : '') }, cb,
        h('span', {}, h('span', { class: 'lab', text: label }), hint ? h('span', { class: 'hint', style: 'display:block', text: hint }) : null));
    },
    seg(label, options, { wide = true } = {}) {
      const id = 'g' + Math.random().toString(36).slice(2, 9);
      return h('div', { class: 'field' + (wide ? ' wide' : '') }, h('span', { class: 'lab', id }, label),
        h('div', { class: 'seg full', role: 'group', 'aria-labelledby': id },
          options.map(([text, active, on]) => h('button', { type: 'button', 'aria-pressed': String(active), onclick: on }, text))));
    },
  };
}
const prose = (...kids) => h('p', { class: 'prose' }, ...kids);
function group(title, fields, { collapsible, open = true, summary } = {}) {
  const body = h('div', { class: 'fields' }, fields);
  if (!collapsible) return h('section', { class: 'group' }, h('h3', { text: title }), body);
  return h('details', { class: 'group', open }, h('summary', {}, title, summary ? h('span', { class: 'faint', text: summary }) : null), body);
}

// ---------------------------------------------------------------- results stage
function makeStage() {
  const root = h('div', { class: 'stage' });
  let handle = null, payload = null;
  const unmount = () => { if (handle) { handle.destroy(); handle = null; } };
  return {
    root,
    destroy() { unmount(); root.replaceChildren(); },
    busy(on) { if (on) root.setAttribute('aria-busy', 'true'); else root.removeAttribute('aria-busy'); },
    hasContent: () => root.childElementCount > 0,
    put(...nodes) { unmount(); payload = null; root.replaceChildren(...nodes); },
    skeleton() {
      unmount(); payload = null;
      root.replaceChildren(h('div', { class: 'skeleton', 'aria-hidden': 'true' },
        h('div', { class: 'sk sk-line' }),
        h('div', { class: 'row' }, [0, 1, 2, 3].map(() => h('div', { class: 'sk sk-k' }))),
        h('div', { class: 'sk sk-chart' }), h('div', { class: 'sk sk-chart short' })));
    },
    show(p) {
      unmount();
      payload = p;
      const host = h('div', { class: 'dash' });
      root.replaceChildren(host);
      try {
        handle = window.VietQuantDashboard.mount(host, p);
      } catch (err) {
        root.replaceChildren(h('div', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), 'The dashboard could not be drawn'), h('p', { text: err.message })));
      }
    },
    retheme() { if (payload) { const p = payload; this.show(p); } },
  };
}

// ---------------------------------------------------------------- configure | results workbench
/**
 * spec: key, title, lede, action ("Run backtest"), busy ("Running backtest"), noun ("backtest"), path,
 * defaults(), presets(), form(F, st, rerender), describe(cfg) -> {title, items[]}, headline(result),
 * exports: [{label, path, suffix}] (POST the run config, download HTML), render(result) -> Node (custom
 * results instead of a dashboard payload).
 */
function configPage(box, intent, spec) {
  const st = (S.pages[spec.key] ??= { cfg: clone(spec.defaults()), mode: 'form', result: null, runConfig: null, state: 'idle', error: null, took: 0, at: 0 });
  if (intent && intent.config) {
    st.cfg = clone(intent.config); st.result = intent.result || null; st.runConfig = intent.result ? clone(intent.config) : null;
    st.mode = 'form'; st.state = intent.result ? 'done' : 'idle'; st.error = null;
  }
  if (st.state === 'running') st.state = st.result ? 'done' : 'idle';
  let ctl = null, timer = 0, undoTimer = 0;
  const stage = makeStage();
  const bar = h('div', { class: 'run-bar' });
  const F = makeFields(() => st.cfg, () => onEdit());
  const formBox = h('div');
  const jsonArea = h('textarea', { rows: 28, spellcheck: 'false', 'aria-label': 'Configuration as JSON' });
  const jsonErr = h('div', { class: 'json-err', role: 'status' });
  const jsonBox = h('div', { class: 'json-wrap', hidden: true }, jsonArea, jsonErr,
    h('p', { class: 'hint faint', text: 'The server checks the configuration when you run it.' }));
  const runBtn = h('button', { class: 'btn btn-primary', type: 'button' }, spec.action, h('kbd', { text: MOD + '\u00a0\u21b5' }));
  const modeBtn = h('button', { class: 'btn btn-quiet btn-small', type: 'button' }, 'Edit as JSON');
  const undoBtn = h('button', { class: 'btn btn-quiet btn-small', type: 'button', hidden: true }, 'Undo');
  const resetBtn = h('button', { class: 'btn btn-quiet', type: 'button' }, 'Reset');

  const rerender = () => { formBox.replaceChildren(...spec.form(F, st, rerender)); };
  const stale = () => st.runConfig && JSON.stringify(st.runConfig) !== JSON.stringify(st.cfg);
  function onEdit() {
    if (st.state === 'idle' && !st.result) renderPlan();
    renderBar();
  }
  function readJson() {
    try {
      const v = JSON.parse(jsonArea.value);
      if (v === null || typeof v !== 'object' || Array.isArray(v)) throw new Error('The configuration must be a JSON object, starting with {.');
      jsonErr.textContent = '';
      return v;
    } catch (err) {
      jsonErr.textContent = err.message;
      throw err;
    }
  }
  function setMode(mode) {
    if (mode === 'json' && st.mode !== 'json') jsonArea.value = JSON.stringify(st.cfg, null, 2);
    if (mode === 'form' && st.mode === 'json') {
      try { st.cfg = readJson(); } catch { jsonArea.focus(); return; }
      rerender();
    }
    st.mode = mode;
    formBox.hidden = mode === 'json';
    jsonBox.hidden = mode !== 'json';
    modeBtn.textContent = mode === 'json' ? 'Edit as form' : 'Edit as JSON';
    onEdit();
  }
  modeBtn.onclick = () => setMode(st.mode === 'json' ? 'form' : 'json');
  jsonArea.addEventListener('input', () => { try { st.cfg = readJson(); onEdit(); } catch { /* shown inline */ } });

  function replaceConfig(next) {
    const before = clone(st.cfg);
    st.cfg = clone(next);
    jsonArea.value = JSON.stringify(st.cfg, null, 2);
    rerender();
    onEdit();
    undoBtn.hidden = false;
    clearTimeout(undoTimer);
    undoBtn.onclick = () => { st.cfg = before; jsonArea.value = JSON.stringify(st.cfg, null, 2); rerender(); onEdit(); undoBtn.hidden = true; };
    undoTimer = setTimeout(() => { undoBtn.hidden = true; }, 8000);
  }
  resetBtn.onclick = () => replaceConfig(spec.defaults());

  const presets = spec.presets();
  const presetSel = h('select', {}, h('option', { value: '' }, 'Choose a preset\u2026'), Object.keys(presets).map((k) => h('option', { value: k }, k)));
  presetSel.onchange = () => { if (presetSel.value) { replaceConfig(presets[presetSel.value]); presetSel.value = ''; } };
  const presetId = 'preset-' + spec.key;
  presetSel.id = presetId;

  function renderPlan() {
    const d = spec.describe(st.cfg);
    stage.put(h('section', { class: 'plan', 'aria-label': 'Run plan' },
      h('h2', { text: d.title }),
      d.items.length ? h('ul', {}, d.items.map((t) => h('li', { text: t }))) : null,
      h('p', { class: 'how' }, `${spec.action} with `, h('kbd', { text: MOD + '\u00a0\u21b5' }), ` or the button below the settings. ${d.after || ''}`)));
  }
  function renderBar() {
    const kids = [];
    if (st.state === 'running') {
      const secs = h('span', { class: 'num', text: '0.0\u00a0s' });
      const t0 = st.started;
      clearInterval(timer);
      timer = setInterval(() => { secs.textContent = fmtSecs(performance.now() - t0); }, 100);
      kids.push(h('span', { class: 'run-state', role: 'status' }, h('span', { class: 'spin' }), `${spec.busy}\u2026`, secs),
        h('button', { class: 'btn btn-small', type: 'button', onclick: cancel }, 'Cancel'));
    } else {
      clearInterval(timer);
      if (st.state === 'invalid') kids.push(h('span', { class: 'run-state fail', role: 'status' }, icon('alert'), 'Fix the highlighted setting to run.'));
      else if (st.state === 'cancelled') kids.push(h('span', { class: 'run-state', role: 'status' }, icon('stop'), st.result ? 'Cancelled. The previous result is still shown.' : 'Cancelled.'));
      else if (st.state === 'failed') kids.push(h('span', { class: 'run-state fail', role: 'status' }, icon('alert'), `The ${spec.noun} did not run.`));
      if (st.result && st.state !== 'failed') {
        if (stale()) kids.push(h('span', { class: 'run-state stale' }, icon('stale'), 'Settings changed since this run.', h('button', { class: 'linkish', type: 'button', onclick: runNow }, 'Run again')));
        else if (st.state === 'done' && st.took) kids.push(h('span', { class: 'run-state ok' }, icon('check'), `Finished in ${fmtSecs(st.took)} at ${fmtClock(st.at)}.`));
        else if (st.state === 'done') kids.push(h('span', { class: 'run-state ok' }, icon('check'), 'Reopened from your recent runs.'));
        kids.push(exportsBar());
      }
    }
    bar.replaceChildren(...kids);
    bar.hidden = !kids.length;
  }
  function exportsBar() {
    const acts = [];
    for (const ex of spec.exports || []) {
      acts.push(h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: async (e) => {
        const b = e.currentTarget; b.disabled = true;
        try { const res = await api(ex.path, { method: 'POST', body: st.runConfig }); download(await res.blob(), `vietquant-${spec.key}${ex.suffix}.html`); }
        catch (err) { toast(`${ex.label} failed: ${err.message}`); }
        finally { b.disabled = false; }
      } }, ex.label));
    }
    if (!spec.render) acts.push(h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => download(new Blob([JSON.stringify(st.result.payload)], { type: 'application/json' }), `vietquant-${spec.key}-payload.json`) }, 'Download data'));
    const copy = h('button', { class: 'btn btn-quiet btn-small', type: 'button' }, 'Copy configuration');
    copy.onclick = async () => {
      try { await copyText(JSON.stringify(st.runConfig, null, 2)); copy.replaceChildren(icon('check'), 'Copied'); setTimeout(() => copy.replaceChildren('Copy configuration'), 1600); }
      catch (err) { toast(err.message); }
    };
    acts.push(copy);
    return h('div', { class: 'exports' }, acts);
  }
  function showResult() {
    if (spec.render) stage.put(spec.render(st.result)); else stage.show(st.result.payload);
  }
  function showError(err) {
    stage.put(h('section', { class: 'alert', role: 'alert' },
      h('h2', {}, icon('alert'), `The ${spec.noun} did not run`),
      h('p', { text: err.message }),
      h('p', { class: 'muted', text: 'Your settings are unchanged. Adjust them and try again.' }),
      h('div', { class: 'actions' }, h('button', { class: 'btn', type: 'button', onclick: runNow }, 'Try again'),
        st.result ? h('button', { class: 'btn btn-quiet', type: 'button', onclick: () => { st.state = 'done'; showResult(); renderBar(); } }, 'Show the previous result') : null)));
  }
  function cancel() { if (ctl) { ctl.abort(); } }
  function setRunning(on) {
    runBtn.disabled = on;
    if (on) { runBtn.setAttribute('aria-busy', 'true'); runBtn.replaceChildren(h('span', { class: 'spin' }), spec.action); }
    else { runBtn.removeAttribute('aria-busy'); runBtn.replaceChildren(spec.action, h('kbd', { text: MOD + '\u00a0\u21b5' })); }
  }
  async function runNow() {
    if (ctl) return;
    let config;
    if (st.mode === 'json') {
      try { config = readJson(); st.cfg = config; } catch { jsonArea.focus(); st.state = 'invalid'; renderBar(); return; }
    } else {
      const bad = F.validate();
      if (bad) { const d = bad.closest('details'); if (d) d.open = true; bad.focus(); st.state = 'invalid'; renderBar(); return; }
      config = st.cfg;
    }
    const mine = (ctl = new AbortController());
    st.state = 'running'; st.started = performance.now();
    setRunning(true);
    if (st.result && stage.hasContent()) stage.busy(true); else stage.skeleton();
    renderBar();
    announce(spec.busy + '\u2026');
    try {
      const result = await apiJson(spec.path, { method: 'POST', body: config, signal: mine.signal });
      st.result = result; st.runConfig = clone(config); st.state = 'done';
      st.took = performance.now() - st.started; st.at = Date.now();
      stage.busy(false);
      showResult();
      addHistory(spec.key, config, result, spec.headline(result));
      announce(`${humanize(spec.noun)} finished.`);
    } catch (err) {
      stage.busy(false);
      if (err.name === 'AbortError') {
        st.state = 'cancelled';
        if (st.result) showResult(); else renderPlan();
        announce('Cancelled.');
      } else {
        st.state = 'failed'; st.error = err;
        showError(err);
        announce(`Error: ${err.message}`);
      }
    } finally {
      ctl = null;
      setRunning(false);
      renderBar();
    }
  }
  runBtn.onclick = runNow;

  const config = h('section', { class: 'config', 'aria-label': 'Settings' },
    h('div', { class: 'config-head' },
      h('div', { class: 'field' }, h('label', { class: 'lab', for: presetId, text: 'Start from' }), presetSel), modeBtn),
    h('div', { class: 'config-body' }, formBox, jsonBox),
    h('div', { class: 'config-foot' }, runBtn, undoBtn, resetBtn));
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: spec.title }), spec.lede ? h('p', { class: 'lede', text: spec.lede }) : null),
    h('div', { class: 'workbench' }, config, h('section', { class: 'results', 'aria-label': 'Results' }, bar, stage.root))));
  rerender();
  if (st.mode === 'json') { st.mode = 'form'; setMode('json'); }
  if (st.state === 'failed' && st.error) showError(st.error);
  else if (st.result) showResult(); else renderPlan();
  renderBar();
  if (intent && intent.run) runNow();
  return {
    run: runNow,
    retheme: () => { if (st.result && !spec.render) stage.retheme(); },
    destroy() { if (ctl) ctl.abort(); clearInterval(timer); clearTimeout(undoTimer); stage.destroy(); },
  };
}

// ---------------------------------------------------------------- backtest page
const DEFAULT_BACKTEST = () => ({
  title: 'SMA crossover backtest',
  data: { synthetic: { symbols: ['IDX', 'TECH', 'BANK', 'ENERGY'], periods: 1260, seed: 11 } },
  strategy: { name: 'sma_crossover', params: { fast: 20, slow: 100 } },
  account: { initial_cash: '1000000' },
  costs: { commission_bps: '5' },
  slippage: { model: 'fixed_bps', bps: '2' },
  benchmark: 'IDX',
});
const listEnc = (raw) => raw.split(/[\s,;]+/).filter(Boolean);
const numOrText = (s) => (Number.isFinite(Number(s)) ? Number(s) : s);
function suggestValues(def) {
  if (typeof def !== 'number') return [def];
  const integer = Number.isInteger(def);
  const vals = [0.5, 0.75, 1, 1.5, 2].map((k) => (integer ? Math.max(1, Math.round(def * k)) : Number((def * k).toPrecision(3))));
  return [...new Set(vals)];
}
const fileInfo = (name) => S.files.find((x) => x.name === name);

function backtestForm(F, st, rerender) {
  const c = st.cfg, cat = S.catalog;
  const strategies = Object.keys(cat.strategies);
  const stratName = getPath(c, 'strategy.name');
  const def = cat.strategies[stratName];
  const params = def ? def.params : {};
  const isCsv = c.data && c.data.csv !== undefined;
  const isPlugin = !isCsv && c.data && c.data.source !== undefined;
  const symbolsOf = () => {
    if (isCsv) { const f = fileInfo(c.data.csv); return f && f.symbols ? [...f.symbols] : []; }
    return [...(getPath(c, 'data.synthetic.symbols') || [])];
  };
  if (isCsv && !c.data.csv) { const first = S.files.find((f) => !f.error); if (first) c.data.csv = first.name; }
  const bench = h('div', { class: 'slot' });
  const renderBench = () => {
    const syms = symbolsOf();
    if (c.benchmark && !syms.includes(c.benchmark)) syms.push(c.benchmark);
    bench.replaceChildren(F.select('Benchmark', 'benchmark', [['', 'None'], ...syms.map((s) => [s, s])], { wide: true, hint: 'One of the data symbols. Its buy-and-hold curve is drawn next to the strategy.' }));
  };
  const pl = cat.plugins || { data_sources: [], cost_models: [], slippage_models: [], market_makers: [] };
  const sources = [
    ['Synthetic', !isCsv && !isPlugin, () => { if (isCsv || isPlugin) { c.data = { synthetic: { symbols: ['AAA', 'BBB', 'CCC', 'DDD'], periods: 1260, seed: 7 } }; delete c.benchmark; rerender(); } }],
    ['Workspace CSV', isCsv, () => { if (!isCsv) { const f = S.files.find((x) => !x.error); c.data = { csv: f ? f.name : '' }; delete c.benchmark; rerender(); } }],
  ];
  if (pl.data_sources.length || isPlugin) sources.push(['Plugin', isPlugin, () => { if (!isPlugin) { c.data = { source: { name: pl.data_sources[0] || '', params: {} } }; delete c.benchmark; rerender(); } }]);
  const dataFields = [F.seg('Source', sources)];
  if (isPlugin) {
    const names = [...new Set([...pl.data_sources, c.data.source.name].filter(Boolean))];
    dataFields.push(F.select('Data source plugin', 'data.source.name', names.map((n) => [n, n]), { wide: true }),
      prose('Plugin parameters (data.source.params) are edited as JSON.'));
  } else if (isCsv) {
    const names = S.files.filter((f) => !f.error).map((f) => f.name);
    if (c.data.csv && !names.includes(c.data.csv)) names.push(c.data.csv);
    const f = fileInfo(c.data.csv);
    dataFields.push(names.length
      ? F.select('File', 'data.csv', names.map((n) => [n, n]), { wide: true, hint: f && !f.error ? `${plural(f.symbols.length, 'symbol')}, ${plural(f.rows, 'row')}, ${(f.start || '').slice(0, 10)} to ${(f.end || '').slice(0, 10)}.` : null, onSet: () => { delete c.benchmark; rerender(); } })
      : prose('The workspace has no CSV bars yet. ', h('a', { href: '#/data', text: 'Add a file on the Data page' }), '.'));
  } else {
    dataFields.push(
      F.input('Symbols', 'data.synthetic.symbols', { kind: 'list', wide: true, hint: 'Comma separated, 1 to 64 unique names.', onSet: renderBench }),
      F.input('Bars', 'data.synthetic.periods', { kind: 'int', min: 30, max: 10000, unit: 'days' }),
      F.input('Seed', 'data.synthetic.seed', { kind: 'int', min: 0 }),
      F.input('First bar', 'data.synthetic.start', { kind: 'date', optional: true, hint: 'Default 2019-01-01.' }));
  }
  dataFields.push(bench);

  const strat = [F.select('Strategy', 'strategy.name', strategies.map((s) => [s, stratLabel(s)]).concat(def ? [] : [[stratName, stratName]]), {
    wide: true, hint: def && def.description ? def.description.replace(/``?/g, '') : null,
    onSet: (v) => { c.strategy = { name: v, params: clone(cat.strategies[v].params) }; delete c.sweep; rerender(); },
  })];
  for (const [k, v] of Object.entries(params)) {
    if (typeof v === 'boolean') { strat.push(F.bool(paramLabel(k), 'strategy.params.' + k, { wide: false })); continue; }
    const kind = typeof v === 'number' ? (Number.isInteger(v) && !/gross|weight|threshold|lambda|aversion|penalty/.test(k) ? 'int' : 'num') : v == null ? 'list' : 'text';
    const cur = getPath(c, 'strategy.params.' + k);
    strat.push(F.input(paramLabel(k), 'strategy.params.' + k, {
      kind, unit: paramUnit(k), min: kind === 'int' ? 0 : undefined, optional: true, def: v == null ? null : v,
      placeholder: v == null ? 'All' : undefined, hint: paramHelp(k) || (v == null ? null : cur == null ? `Default ${fmtVal(v)}.` : null),
      wide: v == null || typeof v === 'string',
    }));
  }

  const slipModel = getPath(c, 'slippage.model') || 'none';
  const slipDefs = Object.fromEntries(cat.slippage_models.map((m) => [m.name, m.params]));
  const slipNames = [...cat.slippage_models.map((m) => m.name), ...pl.slippage_models];
  if (!slipNames.includes(slipModel)) slipNames.push(slipModel);
  const slippage = [F.select('Slippage', 'slippage.model', slipNames.map((n) => [n, SLIPPAGE_NAMES[n] || n]), {
    onSet: (v) => { c.slippage = slipDefs[v] ? { model: v, ...clone(slipDefs[v]) } : { model: v, params: {} }; rerender(); },
  })];
  for (const k of Object.keys(slipDefs[slipModel] || {})) slippage.push(F.input(paramLabel(k), 'slippage.' + k, { kind: 'dec', unit: paramUnit(k), min: 0 }));
  if (!slipDefs[slipModel]) slippage.push(prose('Plugin model parameters (slippage.params) are edited as JSON.'));
  const costPlugin = !!(c.costs && c.costs.model);
  const costFields = [];
  if (pl.cost_models.length || costPlugin) {
    const cn = [...new Set([...pl.cost_models, costPlugin ? c.costs.model : null].filter(Boolean))];
    costFields.push(F.select('Cost model', 'costs.model', [['', 'Built-in fees'], ...cn.map((n) => [n, n])], { wide: true, onSet: (v) => { c.costs = v ? { model: v, params: {} } : {}; rerender(); } }));
  }
  if (costPlugin) costFields.push(prose('Plugin model parameters (costs.params) are edited as JSON.'));
  else costFields.push(
    F.input('Commission', 'costs.commission_bps', { kind: 'dec', unit: 'bps', min: 0, optional: true, def: 0 }),
    F.input('Sell tax', 'costs.sell_tax_bps', { kind: 'dec', unit: 'bps', min: 0, optional: true, def: 0 }),
    F.input('Fee per unit', 'costs.per_unit', { kind: 'dec', min: 0, optional: true, def: 0 }),
    F.input('Minimum commission', 'costs.min_commission', { kind: 'dec', min: 0, optional: true, def: 0 }));

  const numericParams = Object.entries(params).filter(([, v]) => typeof v === 'number').map(([k]) => k);
  const sweepOn = !!c.sweep;
  const sweep = [F.checkbox('Sweep parameters', sweepOn, (on) => {
    if (!on) delete c.sweep;
    else if (numericParams.length) {
      const k = numericParams[0];
      c.sweep = { x: { param: k, values: suggestValues(params[k]) }, metric: 'sharpe' };
    } else { toast('This strategy has no numeric parameters to sweep.', 'info'); }
    rerender();
  }, { hint: 'Runs every combination, up to 400, and deflates the best Sharpe ratio for the number of runs.' })];
  if (sweepOn) {
    const opts = numericParams.map((k) => [k, paramLabel(k)]);
    const vals = (axis) => F.input('Values', `sweep.${axis}.values`, { enc: (r) => listEnc(r).map(numOrText), dec: (v) => v.join(', '), hint: 'Comma separated.' });
    sweep.push(
      F.select('First parameter', 'sweep.x.param', opts, { onSet: (v) => { c.sweep.x.values = suggestValues(params[v]); rerender(); } }), vals('x'),
      F.select('Second parameter', 'sweep.y.param', [['', 'None'], ...opts], {
        onSet: (v) => { if (v) c.sweep.y.values = suggestValues(params[v]); else delete c.sweep.y; rerender(); },
      }),
      c.sweep.y ? vals('y') : h('span'),
      F.select('Rank by', 'sweep.metric', cat.sweep_metrics.map((m) => [m, humanize(m === 'cagr' ? 'CAGR' : m)]), { wide: true }));
  }

  const factorOn = !!getPath(c, 'analysis.factor');
  const analysis = [F.checkbox('Momentum factor panel', factorOn, (on) => {
    if (on) setPath(c, 'analysis.factor', { type: 'momentum', lookback: 126, skip: 21, horizon: 21 });
    else delete c.analysis.factor;
    rerender();
  }, { hint: 'Information coefficient and quantile returns of past-return momentum.' })];
  if (factorOn) for (const k of ['lookback', 'skip', 'horizon']) analysis.push(F.input(paramLabel(k), 'analysis.factor.' + k, { kind: 'int', min: 0, unit: 'bars' }));
  analysis.push(F.input('Periods per year', 'analysis.periods_per_year', { kind: 'int', min: 1, optional: true, def: 252 }),
    F.input('Rolling window', 'analysis.rolling_window', { kind: 'int', min: 5, optional: true, def: 63, unit: 'bars' }));

  const out = [
    group('Run', [F.input('Title', 'title', { wide: true })]),
    group('Data', dataFields),
    group('Strategy', strat),
    group('Account', [
      F.input('Initial cash', 'account.initial_cash', { kind: 'dec', min: 0 }),
      F.input('Max leverage', 'account.max_leverage', { kind: 'dec', min: 0, optional: true, def: 1, unit: '\u00d7' }),
      F.bool('Allow short selling', 'account.allow_short')]),
    group('Costs and execution', [...costFields, ...slippage,
      F.input('Max participation', 'execution.max_participation', { kind: 'dec', min: 0, max: 1, optional: true, placeholder: 'No limit', hint: 'Share of each bar\u2019s volume an order may take, such as 0.05.', wide: true })]),
    group('Parameter sweep', sweep, { collapsible: true, open: sweepOn, summary: sweepOn ? 'On' : 'Off' }),
    group('Analysis', analysis, { collapsible: true, open: factorOn }),
  ];
  renderBench();
  return out;
}

function describeBacktest(c) {
  const items = [];
  const s = c.strategy || {};
  const ps = Object.entries(s.params || {}).filter(([, v]) => v != null && typeof v !== 'object').map(([k, v]) => `${paramLabel(k).toLowerCase()} ${fmtVal(v)}`);
  const d = c.data || {};
  if (d.csv !== undefined) {
    const f = fileInfo(d.csv);
    items.push(d.csv ? (f && !f.error ? `Bars from ${d.csv}: ${plural(f.symbols.length, 'symbol')}, ${plural(f.rows, 'row')}, ${(f.start || '').slice(0, 10)} to ${(f.end || '').slice(0, 10)}.` : `Bars from ${d.csv}.`) : 'Choose a workspace CSV file.');
  } else if (d.source) items.push(`Bars from the ${d.source.name || 'selected'} data source plugin.`);
  else if (d.synthetic) {
    const syn = d.synthetic, syms = syn.symbols || [];
    items.push(`${plural(syms.length, 'synthetic symbol')} (${syms.join(', ')}), ${plural(syn.periods || 0, 'daily bar')}, seed ${fmtVal(syn.seed ?? 0)}${syn.start ? `, from ${String(syn.start).slice(0, 10)}` : ''}.`);
  }
  const acct = c.account || {};
  items.push(`Starts with ${fmtNum(Number(acct.initial_cash || 0), 0)} in cash${acct.max_leverage ? `, leverage up to ${acct.max_leverage}\u00d7` : ''}, ${acct.allow_short ? 'short selling allowed' : 'long only'}.`);
  const costs = c.costs || {};
  const slip = c.slippage || { model: 'none' };
  const slipText = slip.model === 'fixed_bps' ? `${slip.bps}\u00a0bps fixed slippage` : slip.model === 'sqrt_impact' ? `square-root impact slippage (coefficient ${slip.coefficient})` : slip.model === 'none' ? 'no slippage' : `${slip.model} slippage`;
  items.push(costs.model ? `Costs from the ${costs.model} plugin, ${slipText}.` : `${costs.commission_bps ? `${costs.commission_bps}\u00a0bps commission` : 'No commission'}${costs.sell_tax_bps ? `, ${costs.sell_tax_bps}\u00a0bps sell tax` : ''}, ${slipText}.`);
  items.push(c.benchmark ? `Compared with ${c.benchmark} bought and held.` : 'No benchmark.');
  if (c.sweep && c.sweep.x) {
    const nx = (c.sweep.x.values || []).length, ny = c.sweep.y ? (c.sweep.y.values || []).length : 1;
    items.push(`Sweeps ${paramLabel(c.sweep.x.param).toLowerCase()}${c.sweep.y ? ` and ${paramLabel(c.sweep.y.param).toLowerCase()}` : ''}: ${plural(nx * ny, 'run')}, ranked by ${c.sweep.metric || 'sharpe'}, with the best Sharpe ratio deflated for ${fmtInt(nx * ny)} tries.`);
  }
  if (getPath(c, 'analysis.factor')) items.push('Adds a momentum factor panel.');
  return { title: `Backtest ${stratLabel(s.name)}${ps.length ? ` (${ps.join(', ')})` : ''}`, items };
}
const metricMap = (r) => Object.fromEntries(r.payload.metrics.map((m) => [m.key, m]));
const backtestPage = (box, intent) => configPage(box, intent, {
  key: 'backtest', title: 'Backtest', noun: 'backtest', action: 'Run backtest', busy: 'Running backtest',
  lede: 'Event-driven bars with next-bar fills, venue rules, costs and slippage.',
  path: '/api/backtest',
  exports: [{ label: 'Download report', path: '/api/backtest/html', suffix: '' }, { label: 'Download tearsheet', path: '/api/backtest/tearsheet', suffix: '-tearsheet' }],
  defaults: DEFAULT_BACKTEST, presets: () => ({ Default: DEFAULT_BACKTEST(), ...Object.fromEntries(Object.entries(S.catalog.demos.backtests).map(([k, v]) => [humanize(k) + ' demo', v])) }),
  form: backtestForm, describe: describeBacktest,
  headline: (r) => { const m = metricMap(r); return `Return ${fmtMetric(m.total_return)}, Sharpe ${fmtMetric(m.sharpe)}`; },
});

// ---------------------------------------------------------------- regimes page
const REGIME_VOL = [['realized_vol', 'Realised volatility'], ['atr_pct', 'ATR (% of price)'], ['garch', 'GARCH(1,1)']];
const REGIME_DIR = [['efficiency_ratio', 'Efficiency ratio'], ['adx', 'ADX'], ['variance_ratio', 'Variance ratio'], ['hurst', 'Hurst exponent'], ['regression_r2', 'Regression R\u00b2']];
const REGIME_STRATEGIES = {
  trend: { label: 'Trend following (SMA crossover)', make: () => ({ name: 'sma_crossover', params: { fast: 10, slow: 40 } }), params: [['fast', 'Fast window'], ['slow', 'Slow window']] },
  reversion: { label: 'Mean reversion (z-score)', make: () => ({ name: 'zscore_reversion', params: { window: 20, entry: 1.5, exit: 0.3, long_only: true } }), params: [['window', 'Window'], ['entry', 'Entry z-score']] },
};
/** Time span of the configured data, to place train / validation / holdout dates. */
function regimeSpan(c) {
  if (c.data && c.data.csv !== undefined) {
    const f = fileInfo(c.data.csv);
    return f && f.start && f.end ? { t0: Date.parse(f.start), t1: Date.parse(f.end), bars: Math.round(f.rows / Math.max(1, (f.symbols || []).length)) } : null;
  }
  const s = getPath(c, 'data.synthetic');
  if (!s || !s.periods) return null;
  const t0 = Date.parse(s.start || '2019-01-01T00:00:00Z');
  return { t0, t1: t0 + s.periods * 864e5, bars: s.periods };
}
const isoAt = (span, frac) => new Date(span.t0 + (span.t1 - span.t0) * frac).toISOString().slice(0, 10) + 'T00:00:00Z';

function regimeForm(F, st, rerender) {
  const c = st.cfg;
  c.spec ??= {};
  c.strategies ??= {};
  const isCsv = c.data && c.data.csv !== undefined;
  const fileSymbols = () => { const f = fileInfo(c.data && c.data.csv); return f && f.symbols ? f.symbols : []; };
  if (isCsv && !c.data.csv) { const first = S.files.find((f) => !f.error); if (first) { c.data.csv = first.name; c.symbol = (first.symbols || [])[0]; } }
  const dropStudy = () => { delete c.hmm; delete c.jump; delete c.validation; };
  const dataFields = [F.seg('Source', [
    ['Synthetic index', !isCsv, () => { if (isCsv) { c.data = { synthetic: { symbols: [c.symbol || 'IDX'], periods: 3000, seed: 21 } }; dropStudy(); rerender(); } }],
    ['Workspace CSV', isCsv, () => { if (!isCsv) { const f = S.files.find((x) => !x.error); c.data = { csv: f ? f.name : '' }; c.symbol = f ? (f.symbols || [])[0] : undefined; dropStudy(); rerender(); } }],
  ])];
  if (isCsv) {
    const names = S.files.filter((f) => !f.error).map((f) => f.name);
    if (c.data.csv && !names.includes(c.data.csv)) names.push(c.data.csv);
    if (!names.length) dataFields.push(prose('The workspace has no CSV bars yet. ', h('a', { href: '#/data', text: 'Add a file on the Data page' }), '.'));
    else {
      dataFields.push(F.select('File', 'data.csv', names.map((n) => [n, n]), { wide: true, onSet: () => { c.symbol = fileSymbols()[0]; dropStudy(); rerender(); } }));
      dataFields.push(F.select('Symbol', 'symbol', fileSymbols().map((s) => [s, s]), { wide: true }));
    }
  } else {
    dataFields.push(
      F.input('Symbol', 'symbol', { onSet: (v) => { if (v) setPath(c, 'data.synthetic.symbols', [v]); } }),
      F.input('Bars', 'data.synthetic.periods', { kind: 'int', min: 30, max: 10000, unit: 'days', onSet: () => dropStudy() }),
      F.input('Data seed', 'data.synthetic.seed', { kind: 'int', min: 0 }));
  }

  const regime = [
    F.select('Volatility measure', 'spec.volatility', REGIME_VOL),
    F.input('Volatility window', 'spec.vol_window', { kind: 'int', min: 2, optional: true, def: 20, unit: 'bars' }),
    F.select('Direction measure', 'spec.direction', REGIME_DIR),
    F.input('Direction window', 'spec.dir_window', { kind: 'int', min: 2, optional: true, def: 20, unit: 'bars' }),
    F.input('High-volatility quantile', 'spec.vol_quantile', { kind: 'num', min: 0.01, max: 0.99, optional: true, def: 0.7 }),
    F.input('Trending quantile', 'spec.dir_quantile', { kind: 'num', min: 0.01, max: 0.99, optional: true, def: 0.55 }),
    F.input('Hysteresis', 'spec.hysteresis', { kind: 'num', min: 0, max: 0.49, optional: true, def: 0.05 }),
    F.input('Minimum spell', 'spec.min_duration', { kind: 'int', min: 1, optional: true, def: 5, unit: 'bars' }),
    F.input('Percentile window', 'spec.percentile_window', { kind: 'int', min: 10, optional: true, def: 252, unit: 'bars', wide: true, hint: 'Ranks use only this many past bars, so labels never see the future.' }),
  ];

  const span = regimeSpan(c);
  const needSpan = () => { toast('Choose data with known dates before adding this study.'); rerender(); };
  const hmm = [F.checkbox('Fit a Gaussian hidden Markov model', !!c.hmm, (on) => {
    if (!on) delete c.hmm;
    else if (!span) return needSpan();
    else c.hmm = { n_states: 2, features: ['ret', 'vol'], train_end: isoAt(span, 0.5) };
    rerender();
  }, { hint: c.hmm ? `Fitted up to ${String(c.hmm.train_end || 'the end of the sample').slice(0, 10)}; probabilities are filtered, so they use past data only.` : null })];
  if (c.hmm) hmm.push(F.input('States', 'hmm.n_states', { kind: 'int', min: 2, max: 6 }));
  const jump = [F.checkbox('Fit a statistical jump model', !!c.jump, (on) => {
    if (!on) delete c.jump;
    else if (!span) return needSpan();
    else c.jump = { n_states: 2, jump_penalty: 50, train_end: isoAt(span, 0.5) };
    rerender();
  }, { hint: c.jump ? `Centroids fitted up to ${String(c.jump.train_end || 'the end of the sample').slice(0, 10)}; labels are assigned online.` : null })];
  if (c.jump) jump.push(
    F.input('States', 'jump.n_states', { kind: 'int', min: 2, max: 4 }),
    F.input('Jump penalty', 'jump.jump_penalty', { kind: 'num', min: 0, hint: '0 is k-means; larger values give fewer, longer regimes.' }));

  const strategies = [];
  for (const [key, def] of Object.entries(REGIME_STRATEGIES)) {
    strategies.push(F.checkbox(def.label, !!c.strategies[key], (on) => {
      if (on) c.strategies[key] = def.make(); else delete c.strategies[key];
      if (!Object.keys(c.strategies).length) { delete c.trades; if (c.validation) delete c.validation.strategy; }
      else if (c.validation && c.validation.strategy && !c.strategies[c.validation.strategy]) c.validation.strategy = Object.keys(c.strategies)[0];
      rerender();
    }));
    if (c.strategies[key]) for (const [p, label] of def.params) strategies.push(F.input(label, `strategies.${key}.params.${p}`, { kind: 'num', min: 0 }));
  }
  strategies.push(F.checkbox('Trade-level analysis', !!c.trades, (on) => {
    if (!on) delete c.trades;
    else if (!Object.keys(c.strategies).length) { toast('Turn on a strategy first.'); }
    else c.trades = { risk: 'atr:14', indicators: { er: 'efficiency_ratio:20', vol: 'realized_volatility:20' }, bins: 5, heatmap: ['vol', 'er'] };
    rerender();
  }, { hint: 'R-multiples, indicator bins and a heatmap of trade outcomes.' }));

  const valid = [F.checkbox('Walk-forward validation and holdout', !!c.validation, (on) => {
    if (!on) delete c.validation;
    else if (!span) return needSpan();
    else {
      c.validation = { indicator: 'efficiency_ratio:20', percentile_window: 252, first_is_end: isoAt(span, 0.45), step: Math.max(21, Math.round(span.bars * 0.08)), holdout_start: isoAt(span, 0.85), random: { n: 1000, preserve: 'spells' } };
      const first = Object.keys(c.strategies)[0];
      if (first) c.validation.strategy = first;
    }
    rerender();
  }, { hint: c.validation ? 'The holdout can be evaluated once per server session; change the filter or the data to run it again.' : null })];
  if (c.validation) valid.push(
    F.input('Filter indicator', 'validation.indicator', { wide: true, hint: 'A feature spec, such as efficiency_ratio:20.' }),
    F.input('First in-sample end', 'validation.first_is_end', { kind: 'date' }),
    F.input('Holdout start', 'validation.holdout_start', { kind: 'date' }),
    F.input('Step', 'validation.step', { kind: 'int', min: 1, unit: 'bars' }));

  return [
    group('Run', [F.input('Title', 'title', { wide: true }), F.input('Seed', 'seed', { kind: 'int', min: 0 })]),
    group('Data', dataFields),
    group('Regime definition', regime),
    group('Hidden Markov model', hmm, { collapsible: true, open: !!c.hmm, summary: c.hmm ? 'On' : 'Off' }),
    group('Statistical jump model', jump, { collapsible: true, open: !!c.jump, summary: c.jump ? 'On' : 'Off' }),
    group('Strategies', strategies, { collapsible: true, open: Object.keys(c.strategies).length > 0, summary: Object.keys(c.strategies).length ? `${Object.keys(c.strategies).length} on` : 'Off' }),
    group('Validation', valid, { collapsible: true, open: !!c.validation, summary: c.validation ? 'On' : 'Off' }),
  ];
}
function describeRegime(c) {
  const sp = c.spec || {};
  const lab = (list, v) => (list.find(([k]) => k === v) || [v, v || 'n/a'])[1];
  const d = c.data || {};
  const src = d.csv !== undefined ? `${c.symbol || 'the first symbol'} from ${d.csv || 'a workspace file'}` : `${c.symbol || 'IDX'}, ${plural(getPath(c, 'data.synthetic.periods') || 0, 'synthetic daily bar')}, seed ${fmtVal(getPath(c, 'data.synthetic.seed') ?? 0)}`;
  const items = [
    `Data: ${src}.`,
    `Volatility: ${lab(REGIME_VOL, sp.volatility).toLowerCase()} over ${sp.vol_window || 20} bars, high above the ${fmtVal(sp.vol_quantile ?? 0.7)} quantile.`,
    `Direction: ${lab(REGIME_DIR, sp.direction).toLowerCase()} over ${sp.dir_window || 20} bars, trending above the ${fmtVal(sp.dir_quantile ?? 0.55)} quantile.`,
    `Ranks use the past ${fmtInt(sp.percentile_window || 252)} bars only; spells shorter than ${sp.min_duration || 5} bars are merged.`,
  ];
  if (c.hmm) items.push(`Fits a ${c.hmm.n_states}-state hidden Markov model on data up to ${String(c.hmm.train_end).slice(0, 10)}.`);
  if (c.jump) items.push(`Fits a ${c.jump.n_states}-state jump model with penalty ${c.jump.jump_penalty}.`);
  const strats = Object.keys(c.strategies || {});
  if (strats.length) items.push(`Tests ${strats.map((k) => REGIME_STRATEGIES[k] ? REGIME_STRATEGIES[k].label.toLowerCase() : k).join(' and ')} inside each regime.`);
  if (c.validation) items.push(`Validates walk-forward from ${String(c.validation.first_is_end).slice(0, 10)} and holds out data from ${String(c.validation.holdout_start).slice(0, 10)}.`);
  return { title: 'Classify market regimes by direction and volatility', items };
}
const REGIME_KPIS = ['switches', 'switches_single', 'mean_spell', 'short_spells', 'wf_sharpe', 'random_p'];
const regimePage = (box, intent) => configPage(box, intent, {
  key: 'regime', title: 'Regimes', noun: 'regime study', action: 'Run regime study', busy: 'Running regime study',
  lede: 'Direction and volatility regimes from causal percentile ranks, their persistence and their out-of-sample value.',
  path: '/api/regime-study', exports: [{ label: 'Download report', path: '/api/regime-study/html', suffix: '' }],
  defaults: () => clone(S.catalog.demos.regime), presets: () => ({ 'Regime study demo': S.catalog.demos.regime }),
  form: regimeForm, describe: describeRegime,
  headline: (r) => { const m = metricMap(r); return `${fmtMetric(m.switches)} switches, out-of-sample Sharpe ${fmtMetric(m.wf_sharpe)}`; },
});

// ---------------------------------------------------------------- reinforcement learning page
const RL_BOOK = ['vietquant/Execution-v0', 'vietquant/MarketMaking-v0'];
const RL_AGENT_PARAMS = {
  random: [],
  q_learning: [['bins', 'Bins', 1], ['alpha', 'Learning rate'], ['gamma', 'Discount'], ['epsilon_decay', 'Exploration decay']],
  sarsa: [['bins', 'Bins', 1], ['alpha', 'Learning rate'], ['gamma', 'Discount'], ['epsilon_decay', 'Exploration decay']],
  linear_q: [['degree', 'Polynomial degree', 1], ['alpha', 'Learning rate'], ['gamma', 'Discount'], ['epsilon_decay', 'Exploration decay']],
  reinforce: [['degree', 'Polynomial degree', 1], ['alpha', 'Learning rate'], ['gamma', 'Discount']],
  cem: [['degree', 'Polynomial degree', 1], ['population', 'Population', 4], ['rollouts_per_candidate', 'Rollouts per candidate', 1]],
};
const RL_AGENT_NAMES = { random: 'Random', q_learning: 'Tabular Q-learning', sarsa: 'SARSA', linear_q: 'Linear Q-learning', reinforce: 'REINFORCE', cem: 'Cross-entropy method' };
const RL_AGENT_DEFAULTS = {
  random: {},
  q_learning: { bins: 4, alpha: 0.1, gamma: 0.9, epsilon_decay: 0.995 },
  sarsa: { bins: 4, alpha: 0.1, gamma: 0.9, epsilon_decay: 0.995 },
  linear_q: { degree: 1, alpha: 0.05, gamma: 0.9, epsilon_decay: 0.998 },
  reinforce: { alpha: 0.1, gamma: 0.95 },
  cem: { population: 16, rollouts_per_candidate: 2 },
};
const RL_BAR_DATA = (seed, symbols) => ({ synthetic: { symbols, periods: 1500, seed } });
const RL_ENV_NAMES = { 'vietquant/Trading-v0': 'Trading', 'vietquant/Portfolio-v0': 'Portfolio allocation', 'vietquant/Execution-v0': 'Order execution', 'vietquant/MarketMaking-v0': 'Market making' };
/** Per-environment starting points: the same configurations as examples/lab/rl_*.json. */
const RL_ENV_DEFAULTS = {
  'vietquant/Trading-v0': () => clone(S.catalog.demos.rl),
  'vietquant/Portfolio-v0': () => ({
    title: 'RL portfolio: cross-entropy method on four synthetic assets', seed: 7,
    env: { id: 'vietquant/Portfolio-v0', config: { data: RL_BAR_DATA(5, ['AAA', 'BBB', 'CCC', 'DDD']), features: ['returns:5', 'realized_volatility:21'], weights: 'long_only', rebalance_every: 5, commission_bps: 2, slippage_bps: 1, episode_length: 60, random_start: true } },
    split: { train_end: '2021-12-31T00:00:00Z' },
    wrappers: [{ name: 'normalize', clip: 3, episodes: 5 }],
    agent: { name: 'cem', params: { population: 16, rollouts_per_candidate: 2, degree: 2 } },
    train: { episodes: 1600, eval_every: 160, eval_episodes: 10 },
    evaluate: { episodes: 30, baselines: ['equal_weight', 'inverse_volatility', 'random'], n_boot: 1000 },
  }),
  'vietquant/Execution-v0': () => ({
    title: 'RL execution: REINFORCE buying 60 units in a simulated order book', seed: 3,
    env: { id: 'vietquant/Execution-v0', config: { side: 'buy', quantity: 60, horizon_s: 20, decision_ms: 1000 } },
    agent: { name: 'reinforce', params: { alpha: 0.1, bounds: 'observed' } },
    train: { episodes: 1500, eval_every: 150, eval_episodes: 10 },
    evaluate: { episodes: 30, baselines: ['twap', 'aggressive', 'passive', 'random'], n_boot: 1000 },
  }),
  'vietquant/MarketMaking-v0': () => ({
    title: 'RL market making: cross-entropy method in a simulated order book', seed: 3,
    env: { id: 'vietquant/MarketMaking-v0', config: { episode_s: 30, decision_ms: 500, order_size: 5, max_inventory: 50 } },
    agent: { name: 'cem', params: { population: 16, rollouts_per_candidate: 2, bounds: 'observed' } },
    train: { episodes: 800, eval_every: 80, eval_episodes: 10 },
    evaluate: { episodes: 30, baselines: ['avellaneda_stoikov', 'inventory_skew', 'fixed_spread', 'random'], n_boot: 1000 },
  }),
};

function rlForm(F, st, rerender) {
  const c = st.cfg, cat = S.catalog.rl;
  c.env ??= { id: 'vietquant/Trading-v0', config: {} };
  c.env.config ??= {};
  c.agent ??= { name: 'random', params: {} };
  c.agent.params ??= {};
  c.train ??= {};
  c.evaluate ??= {};
  const envId = c.env.id;
  const isBook = RL_BOOK.includes(envId);
  const info = cat.envs.find((e) => e.id === envId);
  const num = (label, path, opts = {}) => F.input(label, path, { kind: 'num', ...opts });
  const int = (label, path, opts = {}) => F.input(label, path, { kind: 'int', ...opts });
  const envIds = Object.keys(RL_ENV_DEFAULTS).filter((id) => cat.envs.some((e) => e.id === id));
  if (!envIds.includes(envId)) envIds.push(envId);

  const envFields = [F.select('Environment', 'env.id', envIds.map((id) => [id, RL_ENV_NAMES[id] || id]), {
    wide: true, hint: info ? info.summary : null,
    onSet: (v) => { if (!RL_ENV_DEFAULTS[v]) return; const next = RL_ENV_DEFAULTS[v](); next.title = next.title || c.title; st.cfg = next; rerender(); },
  })];
  if (envId === 'vietquant/Execution-v0') {
    envFields.push(F.select('Side', 'env.config.side', [['buy', 'Buy'], ['sell', 'Sell']]), num('Quantity', 'env.config.quantity', { min: 1 }),
      num('Horizon', 'env.config.horizon_s', { min: 1, max: 600, unit: 's' }), int('Decision interval', 'env.config.decision_ms', { min: 100, unit: 'ms' }));
  } else if (envId === 'vietquant/MarketMaking-v0') {
    envFields.push(num('Episode length', 'env.config.episode_s', { min: 1, max: 600, unit: 's' }), int('Decision interval', 'env.config.decision_ms', { min: 100, unit: 'ms' }),
      num('Order size', 'env.config.order_size', { min: 1 }), num('Max inventory', 'env.config.max_inventory', { min: 1 }), num('Inventory penalty', 'env.config.inventory_penalty', { min: 0, optional: true }));
  } else if (envId === 'vietquant/Trading-v0' || envId === 'vietquant/Portfolio-v0') {
    envFields.push(int('Bars', 'env.config.data.synthetic.periods', { min: 300, max: 5000, unit: 'days' }), int('Data seed', 'env.config.data.synthetic.seed', { min: 0 }),
      num('Commission', 'env.config.commission_bps', { min: 0, unit: 'bps' }), num('Slippage', 'env.config.slippage_bps', { min: 0, unit: 'bps' }),
      int('Episode length', 'env.config.episode_length', { min: 5, max: 1000, unit: 'bars' }),
      F.input('Train until', 'split.train_end', { kind: 'date' }),
      F.input('Test from', 'split.test_start', { kind: 'date', optional: true, hint: 'Default: the first bar after training.' }),
      prose('Synthetic daily bars start on 2019-01-01. The agent trains on bars up to the training end and is tested only on later bars.'));
  } else envFields.push(prose('This environment\u2019s settings are edited as JSON.'));

  const agentName = c.agent.name;
  const agentIds = Object.keys(RL_AGENT_PARAMS).filter((a) => cat.agents.includes(a));
  if (!agentIds.includes(agentName)) agentIds.push(agentName);
  const agentFields = [F.select('Algorithm', 'agent.name', agentIds.map((a) => [a, RL_AGENT_NAMES[a] || a]), {
    wide: true, hint: 'More agents are available from the command line and as JSON.',
    onSet: (v) => {
      c.agent = { name: v, params: { ...clone(RL_AGENT_DEFAULTS[v] || {}), ...(isBook ? { bounds: 'observed' } : {}) } };
      const per = v === 'cem' ? (c.agent.params.population || 16) * (c.agent.params.rollouts_per_candidate || 1) : 1;
      c.train.episodes = Math.max(per, Math.round((c.train.episodes || 100) / per) * per);
      rerender();
    },
  })];
  for (const [key, label, min] of RL_AGENT_PARAMS[agentName] || []) agentFields.push((min ? int : num)(label, 'agent.params.' + key, { min: min || 0, optional: true }));
  if (agentName === 'cem') agentFields.push(prose('Training episodes must be a multiple of population \u00d7 rollouts per candidate.'));

  const train = [
    int('Training episodes', 'train.episodes', { min: 1, max: S.catalog.limits.rl_max_train_episodes }),
    int('Validate every', 'train.eval_every', { min: 0, unit: 'episodes', hint: 'Greedy evaluation on training data; 0 turns it off.' }),
    int('Validation episodes', 'train.eval_episodes', { min: 2, max: 20 }),
  ];
  const chosen = new Set((c.evaluate.baselines || []).map((b) => (typeof b === 'string' ? b : b.name)));
  const evalFields = [int('Test episodes', 'evaluate.episodes', { min: 2, max: S.catalog.limits.rl_max_eval_episodes }), int('Bootstrap resamples', 'evaluate.n_boot', { min: 100, max: 5000 })];
  for (const name of info ? info.baselines : []) {
    evalFields.push(F.checkbox(baselineLabel(name, true), chosen.has(name), (on) => {
      const list = (c.evaluate.baselines || []).filter((b) => (typeof b === 'string' ? b : b.name) !== name);
      if (on) list.push(name);
      if (!list.length) { toast('Keep at least one baseline to compare the agent with.', 'info'); rerender(); return; }
      c.evaluate.baselines = info.baselines.filter((n) => list.some((b) => (typeof b === 'string' ? b : b.name) === n));
      rerender();
    }, { wide: false }));
  }
  evalFields.push(prose('The first selected baseline is the reference for paired differences.'));

  const wrappers = c.wrappers ?? (c.wrappers = []);
  const has = (name) => wrappers.find((w) => w.name === name);
  const toggle = (name, make) => (on) => {
    const at = wrappers.findIndex((w) => w.name === name);
    if (on && at < 0) wrappers.push(make()); else if (!on && at >= 0) wrappers.splice(at, 1);
    rerender();
  };
  const wrapFields = [
    F.checkbox('Normalise observations', !!has('normalize'), toggle('normalize', () => ({ name: 'normalize', clip: 3, episodes: 5 })), { hint: 'Statistics are fitted on training data, then frozen.' }),
    F.checkbox('Stack recent observations', !!has('frame_stack'), toggle('frame_stack', () => ({ name: 'frame_stack', k: 2 }))),
  ];
  const stack = wrappers.findIndex((w) => w.name === 'frame_stack');
  if (stack >= 0) wrapFields.push(int('Frames', `wrappers.${stack}.k`, { min: 1, max: 8 }));

  return [
    group('Run', [F.input('Title', 'title', { wide: true }), int('Seed', 'seed', { min: 0 })]),
    group('Environment', envFields),
    group('Agent', agentFields),
    group('Training', train),
    group('Out-of-sample test', evalFields),
    group('Observation wrappers', wrapFields, { collapsible: true, open: wrappers.length > 0, summary: wrappers.length ? `${wrappers.length} on` : 'Off' }),
  ];
}
function describeRl(c) {
  const env = (c.env && c.env.id) || '';
  const agent = (c.agent && c.agent.name) || 'random';
  const tr = c.train || {}, ev = c.evaluate || {};
  const base = (ev.baselines || []).map((b) => baselineLabel(typeof b === 'string' ? b : b.name));
  const items = [`Trains for ${plural(tr.episodes || 0, 'episode')}${tr.eval_every ? `, checking progress every ${fmtInt(tr.eval_every)}` : ''}.`,
    `Tests on ${plural(ev.episodes || 0, 'fresh episode')} against ${base.length ? base.join(', ') : 'no baselines'}, with ${fmtInt(ev.n_boot || 0)} bootstrap resamples for the intervals.`];
  if (getPath(c, 'split.train_end')) items.push(`Training data ends on ${String(c.split.train_end).slice(0, 10)}; testing uses only later bars.`);
  if ((c.wrappers || []).length) items.push(`Observation wrappers: ${c.wrappers.map((w) => w.name.replace('_', ' ')).join(', ')}.`);
  return { title: `Train ${RL_AGENT_NAMES[agent] || agent} on ${(RL_ENV_NAMES[env] || env).toLowerCase()}`, items, after: 'Training runs on this machine and can take a minute.' };
}
const RL_KPIS = ['agent_return', 'best_baseline_return', 'diff_vs_best', 'p_value', 'baselines_beaten'];
const rlPage = (box, intent) => configPage(box, intent, {
  key: 'rl', title: 'Reinforcement learning', noun: 'training run', action: 'Train agent', busy: 'Training agent',
  lede: 'Train an agent, then test it out of sample against simple baselines with bootstrap intervals.',
  path: '/api/rl-experiment', exports: [{ label: 'Download report', path: '/api/rl-experiment/html', suffix: '' }],
  defaults: () => clone(S.catalog.demos.rl),
  presets: () => Object.fromEntries(Object.entries(RL_ENV_DEFAULTS).map(([id, make]) => [RL_ENV_NAMES[id] + ' demo', make()])),
  form: rlForm, describe: describeRl,
  headline: (r) => { const m = metricMap(r); return `Agent ${fmtMetric(m.agent_return)}, beats ${fmtMetric(m.baselines_beaten || { value: null, format: 'int' })} baselines`; },
});

// ---------------------------------------------------------------- order book page
const DEFAULT_BOOK = () => ({
  title: 'Synthetic order book',
  instrument: { symbol: 'SIM-PERP', asset_class: 'perpetual', tick_size: '0.01' },
  duration_s: 120, seed: 42, snapshot_interval_ms: 100, depth: 20,
  agent: { type: 'avellaneda_stoikov' },
});
function bookForm(F, st, rerender) {
  const c = st.cfg, cat = S.catalog;
  const maker = !!c.agent;
  const flow = Object.entries(cat.flow_defaults).map(([k, v]) => F.input(paramLabel(k), 'flow.' + k, { kind: k === 'initial_price' ? 'dec' : 'num', min: 0, optional: true, def: v, unit: paramUnit(k) }));
  const mmNames = ['avellaneda_stoikov', ...((cat.plugins && cat.plugins.market_makers) || []).filter((n) => n !== 'avellaneda_stoikov')];
  if (maker && !mmNames.includes(c.agent.type)) mmNames.push(c.agent.type);
  const builtinMaker = maker && c.agent.type === 'avellaneda_stoikov';
  const agent = [F.checkbox('Quote with a market maker', maker, (on) => {
    if (on) c.agent = { type: 'avellaneda_stoikov' }; else delete c.agent;
    rerender();
  })];
  if (maker && mmNames.length > 1) agent.push(F.select('Market maker', 'agent.type', mmNames.map((n) => [n, n === 'avellaneda_stoikov' ? 'Avellaneda\u2013Stoikov' : n]), { wide: true, onSet: (v) => { c.agent = v === 'avellaneda_stoikov' ? { type: v } : { type: v, params: {} }; rerender(); } }));
  if (maker && !builtinMaker) agent.push(prose('Plugin market maker parameters (agent.params) are edited as JSON.'));
  if (builtinMaker) for (const [k, v] of Object.entries(cat.agent_defaults)) agent.push(F.input(paramLabel(k), 'agent.' + k, { kind: 'num', min: 0, optional: true, def: v, unit: paramUnit(k) }));
  return [
    group('Run', [F.input('Title', 'title', { wide: true })]),
    group('Instrument', [
      F.input('Symbol', 'instrument.symbol'), F.input('Tick size', 'instrument.tick_size', { kind: 'dec', min: 0 }),
      F.input('Duration', 'duration_s', { kind: 'num', min: 1, max: cat.limits.book_max_duration_s, unit: 's' }),
      F.input('Seed', 'seed', { kind: 'int', min: 0 }),
      F.input('Depth', 'depth', { kind: 'int', min: 1, max: 200, unit: 'levels' }),
      F.input('Snapshot every', 'snapshot_interval_ms', { kind: 'int', min: 10, max: 60000, unit: 'ms' })]),
    group('Market maker', agent, { collapsible: true, open: maker, summary: maker ? 'On' : 'Off' }),
    group('Order flow', [...flow, prose('Empty fields use calibrated defaults. Hawkes excitation must stay below its decay.')], { collapsible: true, open: false, summary: 'Advanced' }),
  ];
}
function describeBook(c) {
  const sym = getPath(c, 'instrument.symbol') || 'the instrument';
  const items = [`${fmtVal(c.duration_s || 0)}\u00a0s of Hawkes order flow with price-time priority matching, seed ${fmtVal(c.seed ?? 0)}.`,
    `${plural(c.depth || 0, 'price level')} recorded every ${fmtInt(c.snapshot_interval_ms || 0)}\u00a0ms, tick size ${getPath(c, 'instrument.tick_size') || 'n/a'}.`,
    c.agent ? `${c.agent.type === 'avellaneda_stoikov' ? 'An Avellaneda\u2013Stoikov' : `The ${c.agent.type}`} market maker quotes both sides.` : 'No market maker.'];
  return { title: `Simulate the ${sym} order book`, items };
}
const bookPage = (box, intent) => configPage(box, intent, {
  key: 'book', title: 'Order book', noun: 'simulation', action: 'Simulate order book', busy: 'Simulating order book',
  lede: 'A limit order book driven by Hawkes order flow, with an optional market maker.',
  path: '/api/book', exports: [{ label: 'Download report', path: '/api/book/html', suffix: '' }],
  defaults: DEFAULT_BOOK, presets: () => ({ Default: DEFAULT_BOOK(), 'Order book demo': S.catalog.demos.book }),
  form: bookForm, describe: describeBook,
  headline: (r) => `${plural(r.payload.frames.length, 'snapshot')}, ${plural(r.payload.trades.length, 'trade')}`,
});

// ---------------------------------------------------------------- live page
function livePage(box, intent) {
  const st = (S.pages.live ??= { seed: 42, speed: 5, duration: 120, maker: true, running: false });
  const stage = makeStage();
  const btn = h('button', { class: 'btn btn-primary', type: 'button' });
  const state = h('span', { class: 'stream-state', role: 'status' });
  const speeds = [0.5, 1, 2, 5, 10, 25, 50, 100, 250, 1000];
  const speed = h('select', { id: 'live-speed' }, speeds.map((s) => h('option', { value: s, selected: s === st.speed }, fmtVal(s) + '\u00d7')));
  const seed = h('input', { id: 'live-seed', type: 'text', inputmode: 'numeric', class: 'num-in', value: String(st.seed), autocomplete: 'off' });
  const maker = h('input', { type: 'checkbox', checked: st.maker });
  const url = () => `/api/live?seed=${encodeURIComponent(st.seed)}&speed=${encodeURIComponent(st.speed)}&duration=${encodeURIComponent(st.duration)}&maker=${st.maker ? 1 : 0}`;
  const label = () => { btn.replaceChildren(st.running ? 'Stop stream' : 'Start stream', h('kbd', { text: MOD + '\u00a0\u21b5' })); btn.className = st.running ? 'btn' : 'btn btn-primary'; };
  const idle = () => stage.put(h('section', { class: 'plan' }, h('h2', { text: 'Stream a simulated order book' }),
    h('ul', {}, h('li', { text: `Hawkes order flow replayed in real time at ${fmtVal(st.speed)}\u00d7, seed ${st.seed}, for up to ${st.duration}\u00a0s of market time.` }),
      h('li', { text: st.maker ? 'An Avellaneda\u2013Stoikov market maker quotes both sides.' : 'No market maker.' }),
      h('li', { text: 'Events arrive over Server-Sent Events from this machine; nothing leaves it.' }))));
  function start() {
    const s = Number(seed.value);
    if (!Number.isInteger(s) || s < 0) { seed.setAttribute('aria-invalid', 'true'); seed.focus(); state.textContent = 'Enter a whole number of 0 or more for the seed.'; return; }
    seed.removeAttribute('aria-invalid');
    st.seed = s; st.speed = Number(speed.value); st.maker = maker.checked; st.running = true;
    label();
    state.textContent = `Streaming seed ${st.seed} at ${fmtVal(st.speed)}\u00d7.`;
    stage.show({ kind: 'live', title: `Live order book, seed ${st.seed}`, stream_path: url() });
    announce('Stream started.');
  }
  function stop() {
    st.running = false;
    label();
    state.textContent = 'Stream stopped.';
    idle();
    announce('Stream stopped.');
  }
  const toggle = () => (st.running ? stop() : start());
  btn.onclick = toggle;
  const restart = () => { if (st.running) start(); else { st.speed = Number(speed.value); st.maker = maker.checked; idle(); } };
  speed.onchange = restart; maker.onchange = restart; seed.onchange = restart;
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: 'Live stream' }), h('p', { class: 'lede', text: 'A simulated order book streamed in real time, to test displays and agents against a moving market.' })),
    h('div', { class: 'toolbar' }, btn,
      h('div', { class: 'field' }, h('label', { class: 'lab', for: 'live-speed', text: 'Speed' }), speed),
      h('div', { class: 'field' }, h('label', { class: 'lab', for: 'live-seed', text: 'Seed' }), seed),
      h('label', { class: 'field check' }, maker, h('span', { class: 'lab', text: 'Market maker' })), state),
    stage.root));
  st.running = false;
  label();
  state.textContent = 'Not streaming.';
  idle();
  if (intent && intent.run) start();
  return { run: toggle, retheme: () => stage.retheme(), destroy: () => stage.destroy() };
}

// ---------------------------------------------------------------- market making page
const POLICY_NAMES = { tight_symmetric: 'Tight symmetric quotes', wide_symmetric: 'Wide symmetric quotes', inventory_skew: 'Inventory skew', avellaneda_stoikov: 'Avellaneda\u2013Stoikov' };
const policyLabel = (n) => POLICY_NAMES[n] || humanize(n);
/** Horizontal bars from a shared zero line, drawn in HTML so labels stay at text size. */
function mmChart(title, policies, key, better) {
  const names = Object.keys(policies), vals = names.map((n) => policies[n][key]);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), span = hi - lo || 1;
  const pct = (v) => ((v - lo) / span) * 100;
  const zero = pct(0);
  const best = vals.indexOf(better === 'max' ? Math.max(...vals) : Math.min(...vals));
  return h('section', { class: 'mm-chart' }, h('h3', { text: title }), h('p', { text: better === 'max' ? 'Higher is better.' : 'Lower is better.' }),
    h('div', { class: 'bars', role: 'img', 'aria-label': `${title}: ` + names.map((n, i) => `${policyLabel(n)} ${fmtNum(vals[i], 3)}`).join(', ') },
      names.map((n, i) => h('div', { class: 'bar-row' + (i === best ? ' best' : '') },
        h('span', { class: 'bar-label' }, policyLabel(n), i === best ? h('span', { class: 'faint', text: ' best' }) : null),
        h('span', { class: 'bar-track' },
          h('span', { class: 'bar-fill', style: `left:${Math.min(zero, pct(vals[i]))}%;width:${Math.max(0.5, Math.abs(pct(vals[i]) - zero))}%` }),
          h('span', { class: 'bar-zero', style: `left:${zero}%` })),
        h('span', { class: 'bar-val num', text: fmtNum(vals[i], Math.abs(vals[i]) < 10 ? 3 : 1) })))));
}
function mmResult(r) {
  const cols = [['mean_reward', 'Mean reward'], ['std_reward', 'Reward std.'], ['mean_final_pnl', 'Mean final P&L'], ['mean_abs_inventory', 'Mean |inventory|'], ['mean_fills_per_step', 'Fills per step']];
  const ranked = Object.entries(r.policies).sort((a, b) => b[1].mean_reward - a[1].mean_reward);
  const [bestName, best] = ranked[0];
  return h('div', {},
    h('p', { class: 'statement', text: `${policyLabel(bestName)} earned the highest mean reward, ${fmtNum(best.mean_reward, 3)}, over ${plural(r.episodes, 'episode')} of ${fmtVal(r.episode_s)}\u00a0s.` }),
    h('p', { class: 'mono faint', style: 'margin-bottom: var(--sp-4)', text: `seeds ${r.seed} to ${r.seed + r.episodes - 1}` }),
    h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { text: 'Policy' }), cols.map(([, l]) => h('th', { class: 'n', text: l })))),
      h('tbody', {}, ranked.map(([name, p]) => h('tr', {},
        h('td', {}, policyLabel(name), name === bestName ? h('span', { class: 'faint', text: ' (best reward)' }) : null),
        cols.map(([k]) => h('td', { class: 'n', text: fmtNum(p[k], Math.abs(p[k]) < 10 ? 3 : 2) }))))))),
    h('div', { class: 'charts' }, mmChart('Mean reward', r.policies, 'mean_reward', 'max'), mmChart('Mean absolute inventory', r.policies, 'mean_abs_inventory', 'min'), mmChart('Fills per step', r.policies, 'mean_fills_per_step', 'max')),
    h('p', { class: 'fine', text: 'These reference policies are the baselines any learned market maker should beat on the same seeds.' }));
}
function mmPage(box, intent) {
  const lim = S.catalog.limits;
  return configPage(box, intent, {
    key: 'mm', title: 'Market making', noun: 'evaluation', action: 'Evaluate market makers', busy: 'Evaluating market makers',
    lede: 'Reference quoting policies on the market-making environment, on identical seeds.',
    path: '/api/mm-eval', exports: [],
    defaults: () => ({ episodes: 5, seed: 0, episode_s: 60 }), presets: () => ({ Default: { episodes: 5, seed: 0, episode_s: 60 } }),
    form: (F) => [group('Evaluation', [
      F.input('Episodes', 'episodes', { kind: 'int', min: 1, max: lim.mm_max_episodes }),
      F.input('First seed', 'seed', { kind: 'int', min: 0 }),
      F.input('Episode length', 'episode_s', { kind: 'num', min: 1, max: lim.mm_max_episode_s, unit: 's', wide: true })])],
    describe: (c) => ({ title: 'Compare reference market makers', items: [
      `Runs tight symmetric quotes, wide symmetric quotes and inventory-skewed quotes on the same ${plural(c.episodes || 0, 'episode')}.`,
      `Each episode lasts ${fmtVal(c.episode_s || 0)}\u00a0s of market time; seeds ${fmtVal(c.seed ?? 0)} to ${fmtVal((c.seed || 0) + (c.episodes || 1) - 1)}.`,
      'Reports mean reward, P&L, inventory and fill rate per policy.'] }),
    render: mmResult,
    headline: (r) => { const b = Object.entries(r.policies).sort((a, c) => c[1].mean_reward - a[1].mean_reward)[0]; return `Best: ${policyLabel(b[0])} (${fmtNum(b[1].mean_reward, 3)})`; },
  });
}

// ---------------------------------------------------------------- data page
const safeName = (n) => {
  let s = n.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^\.+/, '').replace(/\.{2,}/g, '.');
  if (!/\.csv$/i.test(s)) s += '.csv';
  return s.replace(/\.csv$/i, '.csv');
};
async function refreshFiles() {
  const r = await apiJson('/api/data');
  S.files = r.files;
  S.workspace = r.workspace;
  return r;
}
function dataPage(box) {
  const st = (S.pages.data ??= { preview: null });
  const tableBox = h('div'), previewBox = h('div', { class: 'data-block' }), inspectBox = h('div', { class: 'data-block' });
  const stage = makeStage();
  const nameIn = h('input', { id: 'up-name', type: 'text', placeholder: 'bars.csv', spellcheck: 'false', autocomplete: 'off' });
  const replace = h('input', { type: 'checkbox' });
  const fileIn = h('input', { type: 'file', accept: '.csv,text/csv', class: 'sr-only', tabindex: '-1', 'aria-hidden': 'true' });
  const pick = h('button', { class: 'btn', type: 'button', onclick: () => fileIn.click() }, 'Choose file\u2026');
  const picked = h('span', { class: 'picked', text: 'No file chosen. You can also drop a file here.' });
  const up = h('button', { class: 'btn btn-primary', type: 'button', disabled: true }, 'Upload file');
  const upMsg = h('div', { role: 'status' });
  const wsLabel = h('span', { class: 'aside mono', title: '' });
  let pending = null;
  const setFile = (f) => {
    pending = f;
    up.disabled = !f;
    picked.textContent = f ? `${f.name}, ${fmtBytes(f.size)}` : 'No file chosen. You can also drop a file here.';
    if (f) nameIn.value = safeName(f.name);
    upMsg.replaceChildren();
  };
  fileIn.onchange = () => setFile(fileIn.files[0] || null);
  async function upload() {
    if (!pending) return;
    if (pending.size > S.catalog.limits.csv_bytes) { upMsg.replaceChildren(h('div', { class: 'field' }, h('div', { class: 'err' }, icon('alert'), h('span', { text: `${pending.name} is ${fmtBytes(pending.size)}; the limit is 20\u00a0MB. Split the file or resample it first.` })))); return; }
    const name = safeName(nameIn.value || pending.name);
    up.disabled = true;
    up.setAttribute('aria-busy', 'true'); up.replaceChildren(h('span', { class: 'spin' }), 'Upload file');
    try {
      const text = await pending.text();
      const info = await apiJson(`/api/data?name=${encodeURIComponent(name)}${replace.checked ? '&replace=1' : ''}`, { method: 'POST', type: 'text/csv', body: text });
      upMsg.replaceChildren(h('span', { class: 'run-state ok' }, icon('check'), `Added ${info.name}: ${plural(info.rows, 'bar')}, ${plural(info.symbols.length, 'symbol')}.`));
      announce('Upload complete.');
      fileIn.value = ''; pending = null; picked.textContent = 'No file chosen. You can also drop a file here.';
      await load();
      preview(info.name);
    } catch (err) {
      upMsg.replaceChildren(h('div', { class: 'field' }, h('div', { class: 'err' }, icon('alert'), h('span', { text: err.message }))));
    } finally { up.removeAttribute('aria-busy'); up.replaceChildren('Upload file'); up.disabled = !pending; }
  }
  up.onclick = upload;
  const drop = h('section', { class: 'upload', 'aria-label': 'Add a CSV file' },
    h('h2', { text: 'Add bars' }),
    h('p', { text: 'Columns symbol, timestamp, open, high, low, close, volume. Timestamps in ISO 8601 with a UTC offset. Up to 20\u00a0MB.' }),
    h('div', { class: 'row pick' }, pick, picked, fileIn),
    h('div', { class: 'row' },
      h('div', { class: 'field' }, h('label', { class: 'lab', for: 'up-name', text: 'Save as' }), nameIn),
      h('label', { class: 'field check' }, replace, h('span', { class: 'lab', text: 'Replace a file with the same name' })), up),
    upMsg);
  for (const ev of ['dragenter', 'dragover']) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); });
  for (const ev of ['dragleave', 'drop']) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); });
  drop.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) { fileIn.value = ''; setFile(f); } });

  async function preview(name) {
    try {
      st.preview = await apiJson('/api/data/' + encodeURIComponent(name));
      renderPreview();
      previewBox.scrollIntoView({ block: 'nearest' });
    } catch (err) { toast(err.message); }
  }
  async function inspect(name) {
    inspectBox.replaceChildren(h('div', { class: 'run-bar' }, h('span', { class: 'run-state', role: 'status' }, h('span', { class: 'spin' }), `Inspecting ${name}\u2026`)), stage.root);
    stage.skeleton();
    inspectBox.scrollIntoView({ block: 'start' });
    try {
      const r = await apiJson(`/api/data/${encodeURIComponent(name)}/inspect`, { method: 'POST', body: {} });
      inspectBox.querySelector('.run-bar').remove();
      stage.show(r.payload);
      announce('Inspection finished.');
    } catch (err) {
      inspectBox.querySelector('.run-bar').remove();
      stage.put(h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), `${name} could not be inspected`), h('p', { text: err.message })));
    }
  }
  function renderPreview() {
    const p = st.preview;
    if (!p) { previewBox.replaceChildren(); return; }
    previewBox.replaceChildren(h('h2', { class: 'section-title', text: `First rows of ${p.name}` }),
      p.error ? h('p', { class: 'note-block', style: 'margin-bottom: var(--sp-3)' }, h('b', { text: 'Note' }), p.error) : null,
      h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
        h('thead', {}, h('tr', {}, p.header.map((c, i) => h('th', { class: i >= 2 ? 'n' : '', text: c })))),
        h('tbody', {}, p.preview.map((r) => h('tr', {}, r.map((c, i) => h('td', { class: i >= 2 ? 'n' : i === 1 ? 'num' : '', text: c }))))))));
  }
  function renderTable() {
    wsLabel.textContent = S.workspace || '';
    wsLabel.title = S.workspace || '';
    if (!S.files.length) {
      tableBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: 'The workspace has no CSV files yet.' }),
        h('p', {}, 'Add a bar file above, or start the app with ', h('span', { class: 'mono', text: '--workspace DIR' }), ' to use a folder that already has some.')));
      return;
    }
    tableBox.replaceChildren(h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, [['File'], ['Size', 'n'], ['Symbols'], ['Rows', 'n'], ['From'], ['To'], ['', 'acts']].map(([t, cls]) => h('th', { class: cls || null, text: t })))),
      h('tbody', {}, S.files.map((f) => h('tr', {},
        h('td', { class: 'file', text: f.name }), h('td', { class: 'n', text: fmtBytes(f.size) }),
        f.error
          ? h('td', { class: 'wrap', colspan: 4 }, h('span', { class: 'why' }, icon('alert'), h('span', { text: `Not a bar file: ${f.error.replace(/^csv /, '')}.` })))
          : [h('td', { class: 'wrap', text: f.symbols.length > 4 ? f.symbols.slice(0, 4).join(', ') + ` and ${f.symbols.length - 4} more` : f.symbols.join(', ') }),
            h('td', { class: 'n', text: fmtInt(f.rows) }),
            h('td', { class: 'num', text: (f.start || '').slice(0, 10) }), h('td', { class: 'num', text: (f.end || '').slice(0, 10) })],
        h('td', { class: 'acts' },
          h('button', { class: 'btn btn-small', type: 'button', onclick: () => preview(f.name) }, 'Preview'),
          f.error ? null : h('button', { class: 'btn btn-small', type: 'button', onclick: () => inspect(f.name) }, 'Inspect'),
          f.error ? null : h('button', { class: 'btn btn-small', type: 'button', onclick: () => go('backtest', { config: { ...DEFAULT_BACKTEST(), title: 'Backtest on ' + f.name, data: { csv: f.name }, benchmark: undefined } }) }, 'Backtest'))))))));
  }
  async function load() {
    try { await refreshFiles(); } catch (err) { tableBox.replaceChildren(h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), 'The workspace could not be read'), h('p', { text: err.message }))); return; }
    renderTable();
  }
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: 'Data' }), h('p', { class: 'lede', text: 'CSV bar files in the workspace folder.' }), wsLabel),
    drop, tableBox, previewBox, inspectBox));
  tableBox.append(h('p', { class: 'faint', text: 'Reading the workspace\u2026' }));
  renderPreview();
  load();
  return { run: () => fileIn.click(), retheme: () => stage.retheme(), destroy() { stage.destroy(); } };
}

// ---------------------------------------------------------------- runs (home)
const START = [
  { route: 'backtest', title: 'Backtest a strategy', text: 'Event-driven bars with next-bar fills, costs, slippage and parameter sweeps, on synthetic or workspace data.', demo: () => S.catalog.demos.backtests.trend, demoLabel: 'Run the trend demo' },
  { route: 'regime', title: 'Study market regimes', text: 'Classify direction and volatility, fit HMM or jump models and validate regime filters walk-forward.', demo: () => S.catalog.demos.regime, demoLabel: 'Run the demo study' },
  { route: 'rl', title: 'Train an RL agent', text: 'Train on a simulated market and test out of sample against baselines, with bootstrap intervals.', demo: () => S.catalog.demos.rl, demoLabel: 'Train the demo agent' },
  { route: 'book', title: 'Simulate an order book', text: 'Hawkes order flow, price-time priority matching and an Avellaneda\u2013Stoikov market maker.', demo: () => S.catalog.demos.book, demoLabel: 'Simulate the demo book' },
  { route: 'live', title: 'Stream a live book', text: 'The same simulated book streamed in real time, from half speed to 1,000\u00d7.', demoLabel: 'Start the stream' },
  { route: 'mm', title: 'Compare market makers', text: 'Reference quoting policies evaluated on identical seeds.', demoLabel: 'Run the comparison' },
  { route: 'data', title: 'Add your own bars', text: 'Upload CSV bars to the workspace, audit their quality and backtest them.' },
];
const KIND_NAMES = { backtest: 'Backtest', book: 'Order book', mm: 'Market making', regime: 'Regimes', rl: 'Reinforcement learning' };
function homePage(box) {
  const startList = h('ul', { class: 'starts' }, START.map((s) => h('li', {},
    h('a', { href: '#/' + s.route, text: s.title }), h('p', { text: s.text }),
    s.demoLabel ? h('button', { class: 'btn btn-small', type: 'button', onclick: () => go(s.route, { config: s.demo ? clone(s.demo()) : undefined, run: true }) }, s.demoLabel) : h('span'))));
  const recent = history.length
    ? h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { text: 'Run' }), h('th', { text: 'Kind' }), h('th', { text: 'Result' }), h('th', { text: 'When' }), h('th', { class: 'acts', text: '' }))),
      h('tbody', {}, history.map((e) => h('tr', {},
        h('td', { class: 'wrap', text: e.title }), h('td', { class: 'kind', text: KIND_NAMES[e.kind] || e.kind }),
        h('td', { class: 'num', text: e.headline || '' }), h('td', { class: 'num faint', text: ago(e.at) }),
        h('td', { class: 'acts' }, h('button', { class: 'btn btn-small', type: 'button', onclick: () => go(e.kind, { config: e.config, result: e.result, run: !e.result }) }, e.result ? 'Open' : 'Run again')))))))
    : h('div', { class: 'empty-state' }, h('p', { text: 'No runs on this device yet.' }), h('p', { text: 'Every run you start is listed here with its configuration, so you can reopen the result in this session or repeat it later.' }));
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: 'Runs' }), h('p', { class: 'lede', text: 'Start a run, or reopen one from this device. Everything runs on this machine.' })),
    h('h2', { class: 'section-title', text: 'Start a run' }), startList,
    h('h2', { class: 'section-title', text: 'Recent runs' }), recent,
    h('p', { class: 'fine', text: 'Results from synthetic or uploaded data are simulations. They are not evidence of tradable performance and are not investment advice.' })));
  return { destroy() {} };
}

// ---------------------------------------------------------------- router
const PAGES = [
  { id: 'home', title: 'Runs', mount: homePage },
  { id: 'backtest', title: 'Backtest', mount: backtestPage },
  { id: 'regime', title: 'Regimes', mount: regimePage },
  { id: 'rl', title: 'Reinforcement learning', mount: rlPage },
  { id: 'book', title: 'Order book', mount: bookPage },
  { id: 'live', title: 'Live stream', mount: livePage },
  { id: 'mm', title: 'Market making', mount: mmPage },
  { id: 'data', title: 'Data', mount: dataPage },
];
const NAV = [[null, ['home']], ['Research', ['backtest', 'regime', 'rl']], ['Market microstructure', ['book', 'live', 'mm']], ['Workspace', ['data']]];
let current = null;
function route() {
  const id = (location.hash.match(/^#\/(\w+)/) || [])[1];
  const page = PAGES.find((p) => p.id === id) || PAGES[0];
  if (current) current.destroy();
  const main = document.getElementById('main');
  main.replaceChildren();
  const intent = S.intent;
  S.intent = null;
  for (const a of document.querySelectorAll('.nav-item')) {
    if (a.dataset.id === page.id) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
  document.title = page.title + ' \u2013 VietQuant';
  try {
    current = page.mount(main, intent);
  } catch (err) {
    current = null;
    main.append(h('div', { class: 'page' }, h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), 'This page could not be shown'), h('p', { text: err.message }),
      h('div', { class: 'actions' }, h('button', { class: 'btn', type: 'button', onclick: () => location.reload() }, 'Reload the app')))));
  }
  main.scrollTop = 0;
  announce(page.title);
}
function go(id, intent) {
  S.intent = intent || null;
  if (location.hash === '#/' + id) route(); else location.hash = '#/' + id;
}

// ---------------------------------------------------------------- command palette
function setTheme(pref) {
  try { localStorage.setItem(THEME_KEY, pref); } catch { /* storage disabled: session only */ }
  applyTheme(pref);
  for (const b of document.querySelectorAll('#theme-seg button')) b.setAttribute('aria-pressed', String(b.dataset.pref === pref));
  if (current && current.retheme) requestAnimationFrame(() => current.retheme());
}
function openPalette() {
  const root = document.getElementById('palette');
  const prevFocus = document.activeElement;
  const cmds = [
    ...PAGES.map((p) => ({ group: 'Go to', label: p.title, run: () => go(p.id) })),
    { group: 'Run', label: 'Run the current page', run: () => current && current.run && current.run() },
    { group: 'Run', label: 'Backtest the trend demo', run: () => go('backtest', { config: clone(S.catalog.demos.backtests.trend), run: true }) },
    { group: 'Run', label: 'Simulate the demo order book', run: () => go('book', { config: clone(S.catalog.demos.book), run: true }) },
    { group: 'Run', label: 'Train the demo RL agent', run: () => go('rl', { config: clone(S.catalog.demos.rl), run: true }) },
    { group: 'Theme', label: 'Use the system theme', run: () => setTheme('system') },
    { group: 'Theme', label: 'Use the light theme', run: () => setTheme('light') },
    { group: 'Theme', label: 'Use the dark theme', run: () => setTheme('dark') },
  ];
  let items = cmds, sel = 0;
  const input = h('input', { type: 'text', placeholder: 'Go to a page or run a command\u2026', role: 'combobox', 'aria-expanded': 'true', 'aria-controls': 'pal-list', 'aria-label': 'Command palette', autocomplete: 'off', spellcheck: 'false' });
  const list = h('ul', { id: 'pal-list', role: 'listbox' });
  const close = () => { root.hidden = true; root.replaceChildren(); if (prevFocus && prevFocus.focus) prevFocus.focus(); };
  const exec = (cmd) => { close(); cmd.run(); };
  const draw = () => {
    list.replaceChildren(...(items.length ? items.map((c, i) => h('li', { role: 'option', id: 'pal-' + i, 'aria-selected': String(i === sel), onclick: () => exec(c), onmousemove: () => { if (sel !== i) { sel = i; draw(); } } },
      h('span', { class: 'g', text: c.group }), c.label)) : [h('li', { class: 'none', text: 'No matching page or command.' })]));
    input.setAttribute('aria-activedescendant', items.length ? 'pal-' + sel : '');
    const active = list.children[sel];
    if (active && active.scrollIntoView) active.scrollIntoView({ block: 'nearest' });
  };
  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    items = cmds.filter((c) => (c.group + ' ' + c.label).toLowerCase().includes(q));
    sel = 0;
    draw();
  });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); sel = Math.min(items.length - 1, sel + 1); draw(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); sel = Math.max(0, sel - 1); draw(); }
    else if (e.key === 'Enter') { e.preventDefault(); if (items[sel]) exec(items[sel]); }
    else if (e.key === 'Escape') { e.preventDefault(); close(); }
    else if (e.key === 'Tab') e.preventDefault();
  });
  root.onmousedown = (e) => { if (e.target === root) close(); };
  root.replaceChildren(h('div', { class: 'pal', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Command palette' }, input, list,
    h('div', { class: 'foot', 'aria-hidden': 'true' }, h('span', {}, h('kbd', { text: '\u2191' }), ' ', h('kbd', { text: '\u2193' }), ' move'), h('span', {}, h('kbd', { text: '\u21b5' }), ' open'), h('span', {}, h('kbd', { text: 'esc' }), ' close'))));
  root.hidden = false;
  draw();
  input.focus();
}

// ---------------------------------------------------------------- boot
function buildNav() {
  const nav = document.getElementById('nav');
  const byId = Object.fromEntries(PAGES.map((p) => [p.id, p]));
  const pref = themePref();
  nav.append(h('a', { class: 'wordmark', href: '#/home' }, h('b', { text: 'VietQuant' }), h('span', { id: 'ver' })));
  for (const [title, ids] of NAV) {
    if (title) nav.append(h('div', { class: 'nav-group', text: title }));
    for (const id of ids) nav.append(h('a', { class: 'nav-item', href: '#/' + id, 'data-id': id, text: byId[id].title }));
  }
  nav.append(h('div', { class: 'nav-spacer' }),
    h('div', { class: 'nav-foot' },
      h('button', { class: 'btn btn-small', type: 'button', onclick: openPalette }, 'Commands', h('kbd', { text: MOD + '\u00a0K' })),
      h('div', { class: 'field' }, h('span', { class: 'lab', id: 'theme-lab', text: 'Theme' }),
        h('div', { class: 'seg full', id: 'theme-seg', role: 'group', 'aria-labelledby': 'theme-lab' },
          [['system', 'System'], ['light', 'Light'], ['dark', 'Dark']].map(([v, l]) => h('button', { type: 'button', 'data-pref': v, 'aria-pressed': String(pref === v), onclick: () => setTheme(v) }, l))))));
}
document.addEventListener('keydown', (e) => {
  const mod = e.metaKey || e.ctrlKey;
  if (mod && e.key.toLowerCase() === 'k') { e.preventDefault(); if (document.getElementById('palette').hidden) openPalette(); }
  else if (mod && e.key === 'Enter') { e.preventDefault(); if (current && current.run && document.getElementById('palette').hidden) current.run(); }
});
window.addEventListener('hashchange', route);
const darkQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
if (darkQuery && darkQuery.addEventListener) darkQuery.addEventListener('change', () => { if (themePref() === 'system' && current && current.retheme) current.retheme(); });

async function init() {
  buildNav();
  try {
    S.catalog = await apiJson('/api/catalog');
    document.getElementById('ver').textContent = S.catalog.version;
    await refreshFiles().catch(() => {});
  } catch (err) {
    document.getElementById('main').append(h('div', { class: 'page' }, h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), 'The app could not start'), h('p', { text: err.message }))));
    return;
  }
  route();
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
