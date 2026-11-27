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
  pipeline: 'Algo pipeline', executor_controller: 'Executor controller', framework: 'Alpha framework', nested: 'Nested execution',
};
const stratLabel = (n) => STRATEGY_NAMES[n] || humanize(n || 'strategy');
/** Structured strategies are started from a working example; their settings are edited as JSON. */
const STRATEGY_STARTERS = {
  pipeline: { schedule: { every: 21 }, select: { top: 2, by: 'momentum' }, weigh: 'risk_parity', limits: { cap: 0.6 }, gross: 0.95, lookback: 126 },
  executor_controller: { executor: { type: 'position', side: 'buy', quantity: '100', barriers: { stop_loss: '0.03', take_profit: '0.06', time_limit: 10 } }, every: 10 },
  framework: { alpha: { name: 'momentum' }, portfolio: 'equal', risk: { name: 'trailing_stop' }, execution: 'immediate', alpha_every: 1, rebalance_every: 21 },
  nested: { outer: { name: 'sma_crossover', params: { fast: 20, slow: 100 } }, algo: 'twap', timeframe: '1d', tz: 'UTC', carry: false },
};
const JSON_PARAMS = {
  pipeline: ['schedule', 'select', 'weigh', 'limits', 'calendar'], executor_controller: ['executor', 'rules'],
  framework: ['alpha', 'portfolio', 'risk', 'execution', 'algo_options'], nested: ['outer', 'algo', 'calendar', 'rules'],
};
const DEC_PARAMS = ['max_child_qty', 'min_quantity', 'band'];
const JSON_HINTS = {
  schedule: 'When to rebalance, such as {"every": 21} bars or {"every": "M"} for month ends.',
  select: 'Which names to hold, such as {"top": 2, "by": "momentum"}. Empty means every symbol.',
  weigh: 'equal, inverse_volatility, risk_parity, hrp, min_variance, or {"method": "risk_parity", "lookback": 126}.',
  limits: 'Weight limits, such as {"cap": 0.6, "delta": 0.05}. Empty means none.',
  calendar: 'A market id such as vn.hose, or weekdays or always. Empty means weekdays.',
  executor: 'The executor to start, as JSON: position, dca or grid with its barriers and levels.',
  rules: 'Optional rules for the executors, as JSON.',
  alpha: 'The signal model: a name such as momentum, ema_cross or mean_reversion, or {"name": "momentum", "lookback": 60}.',
  portfolio: 'How insights become weights: equal, insight_weighted, mean_variance or black_litterman, or {"name": ..., ...}.',
  risk: 'One risk rule or a list, such as {"name": "trailing_stop"}, max_drawdown or sector_cap. Empty means none.',
  execution: 'How orders are sent: immediate, vwap, pov or spread_gated. Empty means immediate.',
  algo_options: 'Optional limits for the execution algorithm, such as {"max_child_qty": "500"}.',
  outer: 'The daily strategy that decides, as {"name": "sma_crossover", "params": {"fast": 20, "slow": 100}}.',
  algo: 'How each day\u2019s orders are worked: twap, vwap, pov or spread_gated, or {"name": ..., ...}.',
};
const STRAT_DESC = {
  framework: 'An alpha model emits insights, portfolio construction turns them into weights, risk rules adjust them and an execution model sends the orders.',
  nested: 'An outer daily strategy decides; its orders are worked by an execution algorithm on finer bars.',
};
/** Labels for the composed strategies' settings, which would otherwise borrow another strategy's wording. */
const STRAT_LABELS = {
  alpha: 'Alpha model', portfolio: 'Portfolio construction', risk: 'Risk rules', execution: 'Execution model', algo_options: 'Algorithm options',
  alpha_every: 'Run alpha every', rebalance_every: 'Rebalance every', flat_tolerance: 'Flat tolerance', min_change: 'Smallest weight change',
  outer: 'Outer strategy', algo: 'Execution algorithm', timeframe: 'Outer bar', tz: 'Time zone', carry: 'Carry unfinished orders to the next day',
  max_child_qty: 'Largest child order', min_quantity: 'Smallest child order', band: 'Price band',
};
const STRAT_UNITS = { alpha_every: 'bars', rebalance_every: 'bars', max_child_qty: 'shares', min_quantity: 'shares' };
const STRAT_HELP = {
  alpha_every: 'How often the alpha model produces insights.', rebalance_every: 'How often the targets are rebuilt and orders sent.',
  flat_tolerance: 'A flat insight counts as a hit when the realised move is within this fraction.', min_change: 'Orders go out only when a target moves by more than this weight.',
  timeframe: 'The decision bar of the outer strategy, such as 1d.', tz: 'The zone whose calendar date is the day, such as Asia/Ho_Chi_Minh for Vietnam.',
  max_child_qty: 'Optional. Caps each child order. Empty means no cap.', min_quantity: 'Child orders below this size are skipped.', band: 'Optional. Keeps child orders within this fraction of the decision price.',
};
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
  spread: ['Spread', 'price units'], spread_bps: ['Spread', 'bps'], volume_limit: ['Volume limit', '\u00d7 bar volume'], price_impact: ['Price impact'],
  gamma: ['Permanent impact \u03b3'], eta: ['Temporary impact \u03b7'], alpha: ['Permanent exponent \u03b1'], beta: ['Temporary exponent \u03b2'], delta: ['Turnover exponent \u03b4'],
  impact_time: ['Impact time', 'bars'], permanent_fraction: ['Permanent impact paid', '\u00d7'], noise_bps: ['Noise', 'bps'], shares_out: ['Shares outstanding'],
  sigma: ['Volatility per bar'], seed: ['Seed'], kappa: ['Impact \u03ba'], resilience: ['Resilience'], every: ['Every', 'bars'], executor: ['Executor'], rules: ['Rules'],
  schedule: ['Schedule'], select: ['Selection'], weigh: ['Weighting'], limits: ['Limits'], calendar: ['Calendar'],
};
const paramLabel = (k) => (PARAMS[k] ? PARAMS[k][0] : humanize(k));
const paramUnit = (k) => (PARAMS[k] ? PARAMS[k][1] : null);
const paramHelp = (k) => (PARAMS[k] ? PARAMS[k][2] : null);
const SLIPPAGE_NAMES = {
  none: 'None', fixed_bps: 'Fixed', sqrt_impact: 'Square-root impact', fixed_spread: 'Fixed spread', volume_share: 'Volume share',
  almgren_chriss: 'Almgren\u2013Chriss impact', transient: 'Transient impact',
};
const SLIPPAGE_HELP = {
  none: 'Orders fill at the reference price.',
  fixed_bps: 'Every market-type fill pays the same number of basis points.',
  sqrt_impact: 'Cost grows with the square root of the order\u2019s share of the bar\u2019s volume.',
  fixed_spread: 'Pays half of a fixed spread: price units plus basis points of the price.',
  volume_share: 'Price moves with the square of the order\u2019s share of bar volume, up to the volume limit (as in Zipline).',
  almgren_chriss: 'Temporary plus permanent impact from the Almgren et al. (2005) fit. The defaults describe US large caps: calibrate them before relying on this.',
  transient: 'Impact that builds with each fill and decays between bars at the resilience rate. Zero resilience keeps it permanent.',
};
const FILL_NAMES = { touch: 'Touch', through: 'Trade through', prob: 'Probability', queue: 'Queue position' };
const FILL_HELP = {
  touch: 'A limit order fills when the price reaches its limit.',
  through: 'A limit order fills only when the price trades beyond its limit by the number of ticks below.',
  prob: 'A touch fills with the chance below, drawn from a seed so the run repeats exactly.',
  queue: 'A limit order waits behind the volume traded at its price, as an estimate from the bar.',
};
const PART_NAMES = { market: 'Market orders', limit: 'Limit orders', at_open: 'Opening auction (ATO)', at_close: 'Closing auction (ATC)', mtl: 'Market-to-limit orders' };
const INTRABAR_NAMES = {
  pessimistic: 'Worst case first (default)', ohlc: 'Open, high, low, close', olhc: 'Open, low, high, close', nearest: 'Nearest extreme to the open first',
};
const INTRABAR_TEXT = {
  pessimistic: 'the stop is assumed to fill first, unless the open already crossed the target',
  ohlc: 'the bar is walked open, high, low, close',
  olhc: 'the bar is walked open, low, high, close',
  nearest: 'the extreme nearer to the open is visited first',
};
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
    /** Tell the page the configuration changed (labels and the plan follow). */
    changed() { onChange(); },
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
        const base = numeric ? numCheck(raw, { kind, min, max, optional }) : (!optional && raw === '' && kind !== 'date' ? 'Enter a value.' : null);
        const msg = base || (o.valid && raw !== '' ? o.valid(raw) : null);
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
    /**
     * Multi-line text bound to a config path. o: rows, hint, optional, json (parse as JSON; a bare word is kept as text),
     * enc(raw) -> value, dec(value) -> raw, valid(raw) -> message | null, remote(raw) -> Promise<{message, note}>.
     */
    area(label, path, o = {}) {
      const { rows = 3, hint, optional, json, enc, dec, valid, remote, wide = true, placeholder } = o;
      const cur = getPath(getCfg(), path);
      const show = (v) => (dec ? dec(v) : json ? (typeof v === 'string' ? v : JSON.stringify(v, null, 2)) : String(v));
      const ta = h('textarea', { rows, spellcheck: 'false', autocomplete: 'off', placeholder, value: cur == null ? '' : show(cur) });
      const err = errorBox();
      const note = h('span', { class: 'hint', 'aria-live': 'polite' });
      let remoteFor = null, remoteMsg = null, timer = 0;
      const parse = (raw) => {
        try { return JSON.parse(raw); } catch (e) { if (/^[A-Za-z_][\w.-]*$/.test(raw)) return raw; throw e; }
      };
      const sync = (raw) => {
        if (raw === '') return optional ? null : 'Enter a value.';
        if (json) { try { parse(raw); } catch { return 'Enter valid JSON, such as {"every": 21}.'; } }
        return valid ? valid(raw) : null;
      };
      const write = () => {
        const raw = ta.value.trim();
        if (sync(raw)) return;
        setPath(getCfg(), path, raw === '' ? undefined : json ? parse(raw) : enc ? enc(raw) : raw);
        if (o.onSet) o.onSet(raw);
        onChange();
      };
      const msg = (raw) => sync(raw) || (remoteFor === raw ? remoteMsg : null);
      const check = (shown) => {
        const m = msg(ta.value.trim());
        if (shown || ta.getAttribute('aria-invalid')) showError(ta, err, m);
        return !m;
      };
      ta.addEventListener('input', () => {
        write();
        if (ta.getAttribute('aria-invalid')) check(true);
        if (remote) {
          clearTimeout(timer);
          const raw = ta.value.trim();
          if (raw === '' || sync(raw)) { note.textContent = ''; return; }
          timer = setTimeout(async () => {
            try {
              const r = await remote(raw);
              if (ta.value.trim() !== raw) return;
              remoteFor = raw; remoteMsg = r.message || null;
              note.textContent = r.note || '';
              showError(ta, err, remoteMsg);
            } catch { /* the run reports a server problem */ }
          }, 350);
        }
      });
      ta.addEventListener('blur', () => check(true));
      checks.push({ el: ta, check });
      const field = wrap(label, ta, { hint, wide, optional, err });
      field.append(note);
      if (remote && cur) setTimeout(() => ta.dispatchEvent(new Event('input')), 0);
      return field;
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
  let handle = null, payload = null, lead = [];
  const unmount = () => { if (handle) { handle.destroy(); handle = null; } };
  return {
    root,
    destroy() { unmount(); root.replaceChildren(); },
    busy(on) { if (on) root.setAttribute('aria-busy', 'true'); else root.removeAttribute('aria-busy'); },
    hasContent: () => root.childElementCount > 0,
    put(...nodes) { unmount(); payload = null; lead = []; root.replaceChildren(...nodes); },
    skeleton() {
      unmount(); payload = null;
      root.replaceChildren(h('div', { class: 'skeleton', 'aria-hidden': 'true' },
        h('div', { class: 'sk sk-line' }),
        h('div', { class: 'row' }, [0, 1, 2, 3].map(() => h('div', { class: 'sk sk-k' }))),
        h('div', { class: 'sk sk-chart' }), h('div', { class: 'sk sk-chart short' })));
    },
    show(p, pre = [], post = []) {
      unmount();
      payload = p;
      lead = [pre, post];
      const host = h('div', { class: 'dash' });
      root.replaceChildren(...pre, host, ...post);
      try {
        handle = window.VietQuantDashboard.mount(host, p);
      } catch (err) {
        root.replaceChildren(h('div', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), 'The dashboard could not be drawn'), h('p', { text: err.message })));
      }
    },
    retheme() { if (payload) { const p = payload, [pre, post] = lead; this.show(p, pre, post); } },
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
  const raw = spec;
  /** Labels and the endpoint may depend on the configuration (the Factor lab has two modes). */
  spec = new Proxy(raw, { get: (t, k) => ((k === 'action' || k === 'busy' || k === 'noun' || k === 'path') && typeof t[k] === 'function' ? t[k](st.cfg) : t[k]) });
  const bodyOf = (cfg) => (raw.body ? raw.body(cfg) : cfg);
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
    if (!ctl) setRunning(false);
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
        try { const res = await api(typeof ex.path === 'function' ? ex.path(st.runConfig) : ex.path, { method: 'POST', body: bodyOf(st.runConfig) }); download(await res.blob(), `vietquant-${spec.key}${ex.suffix}.html`); }
        catch (err) { toast(`${ex.label} failed: ${err.message}`); }
        finally { b.disabled = false; }
      } }, ex.label));
    }
    if (st.result.payload) acts.push(h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => download(new Blob([JSON.stringify(st.result.payload)], { type: 'application/json' }), `vietquant-${spec.key}-payload.json`) }, 'Download data'));
    if (spec.actions) acts.push(...spec.actions(st.result, st.runConfig));
    const copy = h('button', { class: 'btn btn-quiet btn-small', type: 'button' }, 'Copy configuration');
    copy.onclick = async () => {
      try { await copyText(JSON.stringify(bodyOf(st.runConfig), null, 2)); copy.replaceChildren(icon('check'), 'Copied'); setTimeout(() => copy.replaceChildren('Copy configuration'), 1600); }
      catch (err) { toast(err.message); }
    };
    acts.push(copy);
    return h('div', { class: 'exports' }, acts);
  }
  function showResult() {
    if (spec.render) { stage.put(spec.render(st.result)); return; }
    const lead = spec.lead ? spec.lead(st.result, st.runConfig) : [];
    const trail = spec.trail ? spec.trail(st.result, st.runConfig) : [];
    if (st.result.payload) stage.show(st.result.payload, lead, trail); else stage.put(...lead, ...trail);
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
      const result = await apiJson(spec.path, { method: 'POST', body: bodyOf(config), signal: mine.signal });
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
/** Percent fields: the person types 5, the configuration holds 0.05 (a number, or a string where the server wants a decimal). */
const trimNum = (x) => Number(x.toPrecision(12));
const pctNumber = { enc: (r) => trimNum(Number(r) / 100), dec: (v) => String(trimNum(Number(v) * 100)) };
const pctString = { enc: (r) => String(trimNum(Number(r) / 100)), dec: (v) => String(trimNum(Number(v) * 100)) };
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

  const jsonParams = JSON_PARAMS[stratName] || [];
  const strat = [F.select('Strategy', 'strategy.name', strategies.map((s) => [s, stratLabel(s)]).concat(def ? [] : [[stratName, stratName]]), {
    wide: true, hint: STRAT_DESC[stratName] || (def && def.description ? def.description.replace(/``?/g, '') : null),
    onSet: (v) => { c.strategy = { name: v, params: clone(STRATEGY_STARTERS[v] || cat.strategies[v].params) }; delete c.sweep; rerender(); },
  })];
  for (const [k, v] of Object.entries(params)) {
    const label = STRAT_LABELS[k] || paramLabel(k);
    if (jsonParams.includes(k)) {
      strat.push(F.area(label, 'strategy.params.' + k, { json: true, rows: 3, optional: true, hint: JSON_HINTS[k] }));
      continue;
    }
    if (typeof v === 'boolean') { strat.push(F.bool(label, 'strategy.params.' + k, { wide: false })); continue; }
    const kind = DEC_PARAMS.includes(k) ? 'dec' : typeof v === 'number' ? (Number.isInteger(v) && !/gross|weight|threshold|lambda|aversion|penalty|tolerance|min_change/.test(k) ? 'int' : 'num') : v == null ? 'list' : 'text';
    const cur = getPath(c, 'strategy.params.' + k);
    strat.push(F.input(label, 'strategy.params.' + k, {
      kind, unit: STRAT_UNITS[k] || paramUnit(k), min: kind === 'int' ? 0 : undefined, optional: true, def: v == null ? null : v,
      placeholder: v == null ? (DEC_PARAMS.includes(k) ? 'No limit' : 'All') : undefined, hint: STRAT_HELP[k] || paramHelp(k) || (v == null ? null : cur == null ? `Default ${fmtVal(v)}.` : null),
      wide: v == null || typeof v === 'string',
    }));
  }
  if (jsonParams.length) strat.push(prose('This strategy\u2019s structured settings are JSON, checked by the server when you run. The full configuration is also available under Edit as JSON.'));

  const slipModel = getPath(c, 'slippage.model') || 'none';
  const slipDefs = Object.fromEntries(cat.slippage_models.map((m) => [m.name, m.params]));
  const slipNames = [...cat.slippage_models.map((m) => m.name), ...pl.slippage_models];
  if (!slipNames.includes(slipModel)) slipNames.push(slipModel);
  const slippage = [F.select('Slippage model', 'slippage.model', slipNames.map((n) => [n, SLIPPAGE_NAMES[n] || n]), {
    wide: true, hint: SLIPPAGE_HELP[slipModel],
    onSet: (v) => { c.slippage = slipDefs[v] ? { model: v, ...Object.fromEntries(Object.entries(slipDefs[v]).filter(([, x]) => x != null)) } : { model: v, params: {} }; rerender(); },
  })];
  for (const [k, dv] of Object.entries(slipDefs[slipModel] || {})) {
    slippage.push(F.input(paramLabel(k), 'slippage.' + k, { kind: k === 'seed' ? 'int' : 'dec', unit: paramUnit(k), min: 0, optional: dv == null, def: dv, hint: dv == null ? 'Optional. Empty takes it from the data.' : undefined }));
  }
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

  const ex = c.execution || {};
  const tidy = () => {
    if (c.execution && c.execution.type_participation && !Object.keys(c.execution.type_participation).length) delete c.execution.type_participation;
    if (c.execution && !Object.keys(c.execution).length) delete c.execution;
    if (c.exits && !Object.keys(c.exits).length) delete c.exits;
  };
  const exitPct = (label, key, o = {}) => F.input(label, 'exits.' + key, { kind: 'num', unit: '%', min: 0.01, max: o.max, optional: true, hint: o.hint, enc: pctNumber.enc, dec: pctNumber.dec, onSet: tidy });
  const orders = [
    F.select('When a stop and a target trigger in one bar', 'execution.intrabar', [['', INTRABAR_NAMES.pessimistic], ...cat.intrabar_policies.filter((n) => n !== 'pessimistic').map((n) => [n, INTRABAR_NAMES[n] || n])], {
      wide: true, hint: 'Applies to linked exits, such as a bracket\u2019s stop and target. Bars have no tick order, so this is a modelling choice.', onSet: tidy,
    }),
    F.checkbox('Hold stop orders in the app on venues without them', ex.emulate_conditional !== false, (on) => { setPath(c, 'execution.emulate_conditional', on ? undefined : false); tidy(); },
      { hint: 'HOSE and HNX have no exchange stop. Off rejects such orders instead of triggering them locally.' }),
    F.input('Stop release delay', 'execution.stop_latency_bars', { kind: 'int', min: 0, max: 1000, unit: 'bars', optional: true, def: 0, hint: 'A stop triggered on one bar fills this many bars later.', onSet: tidy }),
    F.select('Trailing stop level', 'execution.trail_update', [['', 'After each bar (default)'], ...cat.trail_updates.filter((n) => n !== 'completed').map((n) => [n, 'Also within the bar'])], { onSet: tidy, wide: true }),
    h('p', { class: 'prose', text: 'Protective exits for every entry the strategy makes. Percentages are of the entry fill price.' }),
    exitPct('Stop loss', 'stop_loss_pct', { max: 99.99 }),
    exitPct('Take profit', 'take_profit_pct'),
    exitPct('Trailing stop', 'trailing_pct', { max: 99.99 }),
    exitPct('Trailing starts after a gain of', 'trailing_activation_pct', { hint: 'Needs a trailing stop.' }),
    F.input('Time stop', 'exits.time_stop_bars', { kind: 'int', min: 1, unit: 'bars', optional: true, hint: 'Exit at the market this many bars after the entry fills.', onSet: tidy }),
    exitPct('Stop moves to break-even after a gain of', 'breakeven_after_pct', { hint: 'Needs a stop loss.' }),
  ];
  const fillPolicy = getPath(c, 'execution.fill.policy') || 'touch';
  const fillDefs = Object.fromEntries(cat.fill_policies.map((m) => [m.name, m.params]));
  const fills = [F.select('Limit order fills', 'execution.fill.policy', cat.fill_policies.map((m) => [m.name, FILL_NAMES[m.name] || m.name]), {
    wide: true, hint: FILL_HELP[fillPolicy],
    onSet: (v) => { if (v === 'touch') { if (c.execution) delete c.execution.fill; } else setPath(c, 'execution.fill', { policy: v, ...clone(fillDefs[v]) }); tidy(); rerender(); },
  })];
  if (fillPolicy === 'through') fills.push(F.input('Ticks beyond the limit', 'execution.fill.through_ticks', { kind: 'int', min: 1, unit: 'ticks' }));
  if (fillPolicy === 'prob') fills.push(F.input('Chance of a fill on a touch', 'execution.fill.p', { kind: 'num', min: 0, max: 1, hint: '0 never fills, 1 always fills.' }), F.input('Seed', 'execution.fill.seed', { kind: 'int', min: 0 }));
  if (fillPolicy === 'queue') fills.push(
    F.input('Queue ahead of the order', 'execution.fill.queue_ratio', { kind: 'num', min: 0, unit: '\u00d7 volume', hint: 'Times the bar\u2019s volume at the order\u2019s price.' }),
    F.input('Queue ahead, in shares', 'execution.fill.queue_ahead', { kind: 'dec', min: 0, optional: true, unit: 'shares', hint: 'Optional. Replaces the multiple of volume.' }),
    F.input('Share the order may take per bar', 'execution.fill.perc', { kind: 'num', min: 0.01, max: 1, hint: 'Of the volume left at the price after the queue.' }));
  fills.push(...slippage,
    F.input('Auction imbalance', 'execution.auction_bps', { kind: 'dec', min: 0, optional: true, def: 0, unit: 'bps', hint: 'Extra cost on opening and closing auction fills.', onSet: tidy }),
    F.input('Max participation', 'execution.max_participation', { kind: 'dec', min: 0, max: 1, optional: true, placeholder: 'No limit', hint: 'Share of each bar\u2019s volume an order may take, such as 0.05.', wide: true, onSet: tidy }),
    ...cat.participation_types.map((t) => F.input(PART_NAMES[t] || t, 'execution.type_participation.' + t, { kind: 'dec', min: 0.0001, max: 1, optional: true, placeholder: 'Same as above', onSet: tidy })));
  const ordersOn = !!(c.exits || ex.intrabar || ex.emulate_conditional === false || ex.stop_latency_bars || ex.trail_update);
  const fillsOn = !!(ex.fill || ex.type_participation || ex.max_participation || ex.auction_bps || (c.slippage && c.slippage.model && !['none', 'fixed_bps'].includes(c.slippage.model)));
  const pctOf = (key, label, o = {}) => F.input(label, key, { kind: 'num', unit: '% a year', min: 0, optional: true, def: 0, enc: pctString.enc, dec: pctString.dec, ...o });
  const financing = [
    pctOf('financing.margin_apr', 'Interest on borrowed cash'),
    pctOf('financing.cash_apr', 'Interest on idle cash'),
    pctOf('financing.default_borrow', 'Fee for borrowing shares to short', { hint: 'Applies to every short position.' }),
    F.checkbox('Hold sale proceeds until they settle', !!(c.financing && c.financing.cash_settlement), (on) => { setPath(c, 'financing.cash_settlement', on || undefined); if (c.financing && !Object.keys(c.financing).length) delete c.financing; },
      { hint: 'Cash from a sale is spendable only after the venue\u2019s settlement days, as on Vietnamese venues.' }),
    F.input('Initial margin', 'margin.initial', { kind: 'num', unit: '%', min: 0.01, max: 100, optional: true, enc: pctString.enc, dec: pctString.dec, hint: 'Share of a position\u2019s value you must fund. Empty turns the margin rules off.', onSet: () => { if (c.margin && !Object.keys(c.margin).length) delete c.margin; } }),
    F.input('Maintenance margin', 'margin.maintenance', { kind: 'num', unit: '%', min: 0.01, max: 100, optional: true, enc: pctString.enc, dec: pctString.dec, hint: 'Positions are liquidated below this level.', onSet: () => { if (c.margin && !Object.keys(c.margin).length) delete c.margin; } }),
  ];
  const financingOn = !!(c.financing || c.margin);
  const boardOn = (key) => { if (ex[key] === true) ex[key] = {}; return ex[key] != null && ex[key] !== false; };
  const board = (key, label, hint, fields) => [
    F.checkbox(label, boardOn(key), (on) => { setPath(c, 'execution.' + key, on ? {} : undefined); tidy(); rerender(); }, { hint }),
    ...(boardOn(key) ? fields : [])];
  const bps = (key, hint) => F.input('Discount', 'execution.' + key + '.discount_bps', { kind: 'dec', min: 0, max: 9999, unit: 'bps', optional: true, def: 0, hint });
  const share = (key, label, hint, field = 'participation') => F.input(label, 'execution.' + key + '.' + field, { kind: 'dec', min: 0.0001, max: 1, optional: true, placeholder: 'No limit', hint });
  const venue = [
    F.select('Position accounting', 'account.oms', [['', 'Netting (default)'], ...cat.oms_modes.filter((m) => m !== 'netting').map((m) => [m, humanize(m)])], {
      wide: true, hint: 'Netting keeps one position per symbol. Hedging keeps a long and a short leg, and only reduce-only orders close a leg.' }),
    ...board('plo', 'HNX post-close orders (PLO)', 'Priceless orders on HNX that fill after the close at the day\u2019s closing price, with no slippage.',
      [share('plo', 'Share of bar volume', 'Caps a bar\u2019s post-close fills. Empty fills in full.')]),
    ...board('negotiated', 'Negotiated (put-through) orders', 'Orders traded off the board at an agreed price. Minimum sizes follow the venue: 20,000 shares on HOSE, 5,000 on HNX.',
      [bps('negotiated', 'What the counterparty asks, relative to the bar\u2019s open.'), share('negotiated', 'Share of bar volume', 'Caps one order\u2019s fill. Empty fills in full.', 'cap_adv')]),
    ...board('odd_lot', 'Odd-lot board', 'Limit orders below one board lot trade on a separate board with its own liquidity.',
      [bps('odd_lot', 'Shifts the tape against the order, so buys see higher prices.'), share('odd_lot', 'Share of bar volume', 'Caps a bar\u2019s odd-lot fills. Empty fills in full.')]),
    F.input('Order rejection chance', 'execution.reject_prob', { kind: 'num', min: 0, max: 1, optional: true, def: 0, hint: 'Each order is refused by the venue with this probability. 0 never refuses.', onSet: tidy }),
    F.input('Rejection seed', 'execution.reject_seed', { kind: 'int', min: 0, optional: true, def: 0, hint: 'The same seed refuses the same orders.', onSet: tidy }),
  ];
  const venueOn = !!(getPath(c, 'account.oms') === 'hedging' || ex.plo || ex.negotiated || ex.odd_lot || ex.reject_prob);
  const out = [
    group('Run', [F.input('Title', 'title', { wide: true })]),
    group('Data', dataFields),
    group('Strategy', strat),
    group('Account', [
      F.input('Initial cash', 'account.initial_cash', { kind: 'dec', min: 0 }),
      F.input('Max leverage', 'account.max_leverage', { kind: 'dec', min: 0, optional: true, def: 1, unit: '\u00d7' }),
      F.bool('Allow short selling', 'account.allow_short')]),
    group('Financing and margin', financing, { collapsible: true, open: financingOn, summary: financingOn ? 'On' : 'Off' }),
    group('Costs', costFields),
    group('Orders and exits', orders, { collapsible: true, open: ordersOn, summary: ordersOn ? 'On' : 'Default' }),
    group('Fills and slippage', fills, { collapsible: true, open: fillsOn, summary: fillsOn ? 'Changed' : 'Default' }),
    group('Boards and venue', venue, { collapsible: true, open: venueOn, summary: venueOn ? 'On' : 'Default' }),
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
  const slipBits = Object.entries(slip).filter(([k]) => k !== 'model' && k !== 'params').map(([k, v]) => `${paramLabel(k).toLowerCase()} ${v}`);
  const slipText = slip.model === 'fixed_bps' ? `${slip.bps}\u00a0bps fixed slippage` : slip.model === 'sqrt_impact' ? `square-root impact slippage (coefficient ${slip.coefficient})` : slip.model === 'none' ? 'no slippage' : `${(SLIPPAGE_NAMES[slip.model] || slip.model).toLowerCase()} slippage${slipBits.length ? ` (${slipBits.join(', ')})` : ''}`;
  items.push(costs.model ? `Costs from the ${costs.model} plugin, ${slipText}.` : `${costs.commission_bps ? `${costs.commission_bps}\u00a0bps commission` : 'No commission'}${costs.sell_tax_bps ? `, ${costs.sell_tax_bps}\u00a0bps sell tax` : ''}, ${slipText}.`);
  items.push(c.benchmark ? `Compared with ${c.benchmark} bought and held.` : 'No benchmark.');
  const ex = c.execution || {}, xt = c.exits || {};
  const pc = (v) => `${fmtVal(trimNum(Number(v) * 100))}%`;
  const exitBits = [xt.stop_loss_pct && `a stop loss ${pc(xt.stop_loss_pct)} below the entry`, xt.take_profit_pct && `a take profit ${pc(xt.take_profit_pct)} above it`,
    xt.trailing_pct && `a ${pc(xt.trailing_pct)} trailing stop${xt.trailing_activation_pct ? ` that starts after a ${pc(xt.trailing_activation_pct)} gain` : ''}`, xt.time_stop_bars && `an exit after ${plural(xt.time_stop_bars, 'bar')}`,
    xt.breakeven_after_pct && `a stop moved to break-even after a ${pc(xt.breakeven_after_pct)} gain`].filter(Boolean);
  if (exitBits.length) items.push(`Every entry gets ${exitBits.join(', ')}.`);
  if (ex.intrabar && ex.intrabar !== 'pessimistic') items.push(`When a stop and a target trigger in one bar, ${INTRABAR_TEXT[ex.intrabar] || ex.intrabar}.`);
  else if (exitBits.length) items.push(`When a stop and a target trigger in one bar, ${INTRABAR_TEXT.pessimistic}.`);
  if (ex.emulate_conditional === false) items.push('Stop orders are rejected on venues that have no exchange stop.');
  if (ex.stop_latency_bars) items.push(`A triggered stop fills ${plural(ex.stop_latency_bars, 'bar')} later.`);
  if (ex.trail_update === 'intrabar') items.push('Trailing stops also move with the current bar\u2019s extreme.');
  const fp = ex.fill;
  if (fp && fp.policy === 'through') items.push(`Limit orders fill only when the price trades ${plural(fp.through_ticks || 1, 'tick')} beyond the limit.`);
  if (fp && fp.policy === 'prob') items.push(`A touched limit order fills with a ${fmtVal(fp.p)} chance (seed ${fmtVal(fp.seed ?? 0)}).`);
  if (fp && fp.policy === 'queue') items.push(`Limit orders wait behind ${fp.queue_ahead != null ? `${fp.queue_ahead} shares` : `${fmtVal(fp.queue_ratio ?? 1)}\u00d7 the bar\u2019s volume at the price`}, then take up to ${pc(fp.perc ?? 1)} of what is left per bar.`);
  const tp = Object.entries(ex.type_participation || {}).map(([k, v]) => `${(PART_NAMES[k] || k).toLowerCase()} ${pc(v)}`);
  if (tp.length) items.push(`Share of bar volume an order may take: ${tp.join(', ')}.`);
  if (c.financing || c.margin) items.push(`Financing and margin rules are on${c.financing && c.financing.cash_settlement ? ', with sale proceeds held until they settle' : ''}.`);
  if (acct.oms === 'hedging') items.push('Positions are kept as separate long and short legs; only reduce-only orders close a leg.');
  if (ex.plo) items.push(`HNX post-close orders fill at the day\u2019s closing price${ex.plo.participation ? `, up to ${pc(ex.plo.participation)} of the bar\u2019s volume` : ''}.`);
  if (ex.negotiated) items.push(`Negotiated orders trade off the board at the agreed price; the counterparty asks ${fmtVal(ex.negotiated.discount_bps || 0)}\u00a0bps${ex.negotiated.cap_adv ? ` and takes up to ${pc(ex.negotiated.cap_adv)} of the bar\u2019s volume` : ''}.`);
  if (ex.odd_lot) items.push(`Odd lots trade on their own board at ${fmtVal(ex.odd_lot.discount_bps || 0)}\u00a0bps against the order${ex.odd_lot.participation ? `, up to ${pc(ex.odd_lot.participation)} of the bar\u2019s volume` : ''}.`);
  if (ex.reject_prob) items.push(`The venue refuses ${pc(ex.reject_prob)} of orders at random (seed ${fmtVal(ex.reject_seed ?? 0)}).`);
  if (s.name === 'pipeline') items.push('The pipeline runs schedule, selection, weighting and limits in order on every bar; its settings are the JSON fields under Strategy.');
  if (s.name === 'executor_controller') items.push('The controller starts the configured executor on each symbol every few bars while none of its own is running; the executor is the JSON field under Strategy.');
  if (s.name === 'framework') items.push('The framework turns the alpha\u2019s insights into weights, passes them through the risk rules and sends orders with the execution model; its models are the JSON fields under Strategy.');
  if (s.name === 'nested') items.push('The outer strategy decides on daily bars and each order is worked by the chosen algorithm on finer bars. Synthetic data has daily bars only, so each order is worked in one slice; load an intraday CSV to see slicing across a day.');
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
  defaults: DEFAULT_BACKTEST,
  presets: () => ({
    Default: DEFAULT_BACKTEST(),
    ...Object.fromEntries(Object.entries(S.catalog.demos.backtests).map(([k, v]) => [humanize(k) + ' demo', v])),
    'Pipeline demo': { ...DEFAULT_BACKTEST(), title: 'Algo pipeline: monthly top-2 momentum, risk parity', strategy: { name: 'pipeline', params: clone(STRATEGY_STARTERS.pipeline) } },
    'Executor controller demo': { ...DEFAULT_BACKTEST(), title: 'Executor controller: position with stop, target and time limit', strategy: { name: 'executor_controller', params: clone(STRATEGY_STARTERS.executor_controller) } },
    'Exits demo': { ...DEFAULT_BACKTEST(), title: 'SMA crossover with stop, target and trailing stop', exits: { stop_loss_pct: 0.05, take_profit_pct: 0.12, trailing_pct: 0.06 } },
    'Alpha framework demo': { ...DEFAULT_BACKTEST(), title: 'Alpha framework: momentum, equal weights, trailing-stop risk', strategy: { name: 'framework', params: clone(STRATEGY_STARTERS.framework) } },
    'Nested execution demo': { ...DEFAULT_BACKTEST(), title: 'Nested execution: SMA crossover worked by TWAP', strategy: { name: 'nested', params: clone(STRATEGY_STARTERS.nested) } },
    'Boards and venue demo': { ...DEFAULT_BACKTEST(), title: 'SMA crossover with a hedging account and 2% order rejections', account: { ...DEFAULT_BACKTEST().account, allow_short: true, oms: 'hedging' }, execution: { reject_prob: 0.02, reject_seed: 7 } },
  }),
  actions: (r, cfg) => [h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => go('optimize', { config: optimizeFrom(cfg) }) }, 'Optimize parameters')],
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
  { route: 'optimize', title: 'Optimize parameters', text: 'Search strategy and exit parameters with grid, random, TPE, CMA-ES and more, walk-forward, with every trial counted.', demo: () => optimizeFrom(DEFAULT_BACKTEST()), demoLabel: 'Optimize the demo strategy' },
  { route: 'factor', title: 'Test a factor', text: 'Write an expression, read its information coefficient and quantile returns, or mine expressions with the search counted.', demo: () => DEFAULT_FACTOR(), demoLabel: 'Evaluate the demo factor' },
  { route: 'portfolio', title: 'Allocate a portfolio', text: 'Minimum variance, mean-risk, risk parity and hierarchical methods with constraints and whole-lot rounding.', demo: () => DEFAULT_PORTFOLIO(), demoLabel: 'Allocate the demo portfolio' },
  { route: 'regime', title: 'Study market regimes', text: 'Classify direction and volatility, fit HMM or jump models and validate regime filters walk-forward.', demo: () => S.catalog.demos.regime, demoLabel: 'Run the demo study' },
  { route: 'rl', title: 'Train an RL agent', text: 'Train on a simulated market and test out of sample against baselines, with bootstrap intervals.', demo: () => S.catalog.demos.rl, demoLabel: 'Train the demo agent' },
  { route: 'book', title: 'Simulate an order book', text: 'Hawkes order flow, price-time priority matching and an Avellaneda\u2013Stoikov market maker.', demo: () => S.catalog.demos.book, demoLabel: 'Simulate the demo book' },
  { route: 'hft', title: 'Replay a tape', text: 'Tick-level market making with queue position, latency and exchange fill models.', demo: () => DEFAULT_HFT(), demoLabel: 'Run the tick-level demo' },
  { route: 'live', title: 'Stream a live book', text: 'The same simulated book streamed in real time, from half speed to 1,000\u00d7.', demoLabel: 'Start the stream' },
  { route: 'mm', title: 'Compare market makers', text: 'Reference quoting policies evaluated on identical seeds.', demoLabel: 'Run the comparison' },
  { route: 'data', title: 'Add your own bars', text: 'Upload CSV bars to the workspace, audit their quality and backtest them.' },
];
const KIND_NAMES = { backtest: 'Backtest', optimize: 'Optimize', factor: 'Factor lab', portfolio: 'Portfolio', hft: 'Tick-level', book: 'Order book', mm: 'Market making', regime: 'Regimes', rl: 'Reinforcement learning' };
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

// ---------------------------------------------------------------- shared research helpers
const VN_SYMBOLS = ['VCB', 'BID', 'CTG', 'HPG', 'FPT', 'VNM', 'MWG', 'VIC', 'GAS', 'SSI', 'VHM', 'MSN'];
const statement = (text) => h('p', { class: 'statement', text });
const provenance = (text) => h('p', { class: 'mono faint', style: 'margin-bottom: var(--sp-4)', text });
const VERDICTS = {
  significant: 'significant even after deflating for every trial',
  not_significant: 'not significant once every trial is counted',
  insufficient: 'not testable yet: the study has too few trials or too short a series',
};
const msNs = { enc: (r) => Math.round(Number(r) * 1e6), dec: (v) => String(trimNum(Number(v) / 1e6)) };
const numCell = (v, d = 3) => h('td', { class: 'n', text: v == null ? 'n/a' : fmtNum(v, d) });

/** Synthetic VN-like names or a workspace CSV, written to `data`. */
function universeFields(F, c, rerender, { bars = [60, 5000], defaults }) {
  const isCsv = c.data && c.data.csv !== undefined;
  if (isCsv && !c.data.csv) { const first = S.files.find((f) => !f.error); if (first) c.data.csv = first.name; }
  const out = [F.seg('Universe', [
    ['Synthetic', !isCsv, () => { if (isCsv) { c.data = clone(defaults); rerender(); F.changed(); } }],
    ['Workspace CSV', isCsv, () => { if (!isCsv) { const f = S.files.find((x) => !x.error); c.data = { csv: f ? f.name : '' }; rerender(); F.changed(); } }],
  ])];
  if (isCsv) {
    const names = S.files.filter((f) => !f.error).map((f) => f.name);
    if (c.data.csv && !names.includes(c.data.csv)) names.push(c.data.csv);
    const f = fileInfo(c.data.csv);
    out.push(names.length
      ? F.select('File', 'data.csv', names.map((n) => [n, n]), { wide: true, hint: f && !f.error ? `${plural(f.symbols.length, 'symbol')}, ${plural(f.rows, 'row')}, ${(f.start || '').slice(0, 10)} to ${(f.end || '').slice(0, 10)}.` : null, onSet: () => { rerender(); F.changed(); } })
      : prose('The workspace has no CSV bars yet. ', h('a', { href: '#/data', text: 'Add a file on the Data page' }), '.'));
  } else {
    out.push(
      F.input('Symbols', 'data.synthetic.symbols', { kind: 'list', wide: true, hint: 'Comma separated. Synthetic prices share market and sector factors, so they move together like a small VN market.' }),
      F.input('Bars', 'data.synthetic.periods', { kind: 'int', min: bars[0], max: bars[1], unit: 'days' }),
      F.input('Seed', 'data.synthetic.seed', { kind: 'int', min: 0 }));
  }
  return out;
}
function dataText(d) {
  if (d && d.csv !== undefined) {
    const f = fileInfo(d.csv);
    return d.csv ? (f && !f.error ? `${d.csv} (${plural(f.symbols.length, 'symbol')}, ${plural(f.rows, 'row')})` : d.csv) : 'a workspace CSV file';
  }
  const s = (d && d.synthetic) || {};
  return `${plural((s.symbols || []).length, 'synthetic symbol')}, ${plural(s.periods || 0, 'daily bar')}, seed ${fmtVal(s.seed ?? 0)}`;
}

// ---------------------------------------------------------------- optimize page
const OPT_EXITS = {
  'exits.stop_loss_pct': ['Stop loss', 'float', 0.02, 0.1],
  'exits.take_profit_pct': ['Take profit', 'float', 0.03, 0.2],
  'exits.trailing_pct': ['Trailing stop', 'float', 0.02, 0.1],
  'exits.trailing_activation_pct': ['Trailing starts after a gain of', 'float', 0.01, 0.05],
  'exits.breakeven_after_pct': ['Break-even after a gain of', 'float', 0.01, 0.05],
  'exits.time_stop_bars': ['Time stop', 'int', 5, 60],
};
const OBJECTIVE_NAMES = {
  sharpe: 'Sharpe ratio', sortino: 'Sortino ratio', calmar: 'Calmar ratio', cagr: 'CAGR', total_return: 'Total return', max_drawdown: 'Max drawdown (shallower is better)',
  volatility: 'Volatility (lower is better)', profit_factor: 'Profit factor', win_rate: 'Win rate', expectancy: 'Expectancy per trade',
  only_profit: 'Loss: total profit only', max_drawdown_relative: 'Loss: return over drawdown', profit_drawdown: 'Loss: profit minus drawdown',
  multi_metric: 'Loss: Sharpe minus twice the drawdown', trade_count_normalised: 'Loss: Sharpe scaled by trade count',
};
const objectiveLabel = (n) => OBJECTIVE_NAMES[n] || humanize(n);
const optLabel = (name) => (OPT_EXITS[name] ? OPT_EXITS[name][0] : paramLabel(name));
const searchable = (cfg) => {
  const def = S.catalog.strategies[cfg.strategy.name];
  return def ? Object.entries(def.params).filter(([k, v]) => typeof v === 'number' && !/gross/.test(k)).map(([k]) => k) : [];
};
function newDim(name, cfg) {
  if (OPT_EXITS[name]) { const [, type, low, high] = OPT_EXITS[name]; return { param: name, type, low, high }; }
  const def = getPath(cfg, 'strategy.params.' + name) ?? S.catalog.strategies[cfg.strategy.name].params[name];
  if (Number.isInteger(def)) return { param: name, type: 'int', low: Math.max(1, Math.round(def * 0.5)), high: Math.max(2, Math.round(def * 2)) };
  return { param: name, type: 'float', low: def ? trimNum(def * 0.5) : 0, high: def ? trimNum(def * 2) : 1 };
}
function defaultSpace(cfg) {
  const space = searchable(cfg).slice(0, 2).map((k) => newDim(k, cfg));
  const names = space.map((d) => d.param);
  return { space, pair: names.includes('fast') && names.includes('slow') ? { a: 'fast', b: 'slow' } : null };
}
/** The Optimize configuration that starts from a Backtest configuration. */
function optimizeFrom(bt) {
  const config = clone(bt);
  delete config.sweep;
  delete config.study;
  return { title: `Optimize ${stratLabel(config.strategy.name)}`, config, ...defaultSpace(config), sampler: 'tpe', trials: 40, workers: 1, seed: 0, objective: 'sharpe', walk: null, study: '' };
}
function optimizeBody(c) {
  const params = {};
  for (const d of c.space) {
    if (d.type === 'categorical') params[d.param] = { type: 'categorical', choices: d.choices || [] };
    else {
      params[d.param] = { type: d.type, low: d.low, high: d.high };
      if (d.step) params[d.param].step = d.step;
      if (d.log) params[d.param].log = true;
    }
  }
  const pairs = c.pair && c.pair.a && c.pair.b ? [[c.pair.a, '<', c.pair.b]] : [];
  const out = { title: c.title, config: c.config, space: pairs.length ? { params, pairs } : params, sampler: c.sampler, trials: c.trials, workers: c.workers, seed: c.seed, objective: c.objective };
  if (c.min_trades) out.min_trades = c.min_trades;
  if (c.walk) out.walk_forward = c.walk;
  if (c.study) out.study = c.study;
  return out;
}
function dimLevels(d) {
  if (d.type === 'categorical') return (d.choices || []).length;
  if (d.step) return Math.floor((d.high - d.low) / d.step + 1e-9) + 1;
  return d.type === 'int' ? d.high - d.low + 1 : null;
}
function dimText(d) {
  if (d.type === 'categorical') return `${optLabel(d.param)} from ${(d.choices || []).join(', ')}`;
  return `${optLabel(d.param)} ${fmtVal(d.low)} to ${fmtVal(d.high)}${d.step ? ` in steps of ${fmtVal(d.step)}` : ''}${d.log ? ' on a log scale' : ''}`;
}

function optimizeForm(F, st, rerender) {
  const c = st.cfg, cat = S.catalog, opt = cat.optimize, lim = cat.limits;
  c.space ??= [];
  c.walk ??= null;
  c.config ??= DEFAULT_BACKTEST();
  const strategies = Object.keys(cat.strategies).filter((n) => !cat.strategies[n].error);
  const setPair = () => { const names = c.space.filter((d) => d.type !== 'categorical').map((d) => d.param); if (c.pair && !(names.includes(c.pair.a) && names.includes(c.pair.b))) c.pair = null; };
  setPair();
  const bt = describeBacktest(c.config).items;
  const back = [
    F.select('Strategy', 'config.strategy.name', strategies.map((s) => [s, stratLabel(s)]), {
      wide: true,
      onSet: (v) => { c.config.strategy = { name: v, params: clone(STRATEGY_STARTERS[v] || cat.strategies[v].params) }; Object.assign(c, defaultSpace(c.config)); rerender(); F.changed(); },
    }),
    ...bt.slice(0, 3).map((t) => prose(t)),
    h('div', { class: 'field wide' }, h('div', {}, h('button', { class: 'btn btn-small', type: 'button', onclick: () => go('backtest', { config: clone(c.config) }) }, 'Edit in Backtest'))),
    prose('The data, account, costs and execution settings come from the Backtest configuration. Edit the whole of it under Edit as JSON, or in Backtest.'),
  ];

  const rows = [];
  c.space.forEach((d, i) => {
    const base = `space.${i}`;
    const setType = (type) => {
      if (type === d.type) return;
      if (type === 'categorical') { d.choices = [d.low, d.high].filter((x) => x != null); delete d.low; delete d.high; delete d.step; delete d.log; }
      else {
        if (d.type === 'categorical') { const nums = (d.choices || []).filter((x) => typeof x === 'number'); d.low = nums.length ? Math.min(...nums) : 1; d.high = nums.length > 1 ? Math.max(...nums) : d.low + 10; delete d.choices; }
        if (type === 'int') { d.low = Math.round(d.low); d.high = Math.round(d.high); if (d.step) d.step = Math.max(1, Math.round(d.step)); }
      }
      d.type = type; rerender(); F.changed();
    };
    const num = d.type === 'int' ? 'int' : 'num';
    const fields = d.type === 'categorical'
      ? [F.input('Choices', `${base}.choices`, { kind: 'text', wide: true, hint: 'Comma separated values to try.', enc: (r) => listEnc(r).map(numOrText), dec: (v) => v.join(', ') })]
      : [F.input('Lowest', `${base}.low`, { kind: num, unit: d.param.endsWith('_pct') ? 'fraction' : null }), F.input('Highest', `${base}.high`, { kind: num, unit: d.param.endsWith('_pct') ? 'fraction' : null }),
        F.input('Step', `${base}.step`, { kind: num, min: d.type === 'int' ? 1 : 0, optional: true, placeholder: 'Any', hint: 'Optional. The grid sampler needs a step for decimals.' }),
        F.bool('Spread draws evenly on a log scale', `${base}.log`, { wide: false })];
    rows.push(h('div', { class: 'sub' },
      h('div', { class: 'sub-head' }, h('b', { text: optLabel(d.param) }), h('span', { class: 'faint mono', text: d.param }),
        h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => { c.space.splice(i, 1); setPair(); rerender(); F.changed(); } }, 'Remove')),
      F.seg('Search as', [['Whole numbers', d.type === 'int', () => setType('int')], ['Decimals', d.type === 'float', () => setType('float')], ['Choices', d.type === 'categorical', () => setType('categorical')]]),
      ...fields));
  });
  const used = new Set(c.space.map((d) => d.param));
  const addable = [...searchable(c.config), ...Object.keys(OPT_EXITS)].filter((n) => !used.has(n));
  const adderId = 'add-param';
  const adder = h('select', { id: adderId }, h('option', { value: '' }, 'Choose a parameter\u2026'), addable.map((n) => h('option', { value: n }, `${optLabel(n)}${n.includes('.') ? ' (exit)' : ''}`)));
  adder.onchange = () => { if (adder.value) { c.space.push(newDim(adder.value, c.config)); rerender(); F.changed(); } };
  const numeric = c.space.filter((d) => d.type !== 'categorical').map((d) => [d.param, optLabel(d.param)]);
  const space = [
    ...rows,
    h('div', { class: 'field wide' }, h('label', { class: 'lab', for: adderId, text: 'Add a parameter to search' }), adder,
      h('span', { class: 'hint', text: 'Strategy parameters, and the exit rules (fractions of the entry price, so 0.05 is 5%).' })),
  ];
  if (!c.space.length) space.unshift(prose('Nothing to search yet. Add at least one parameter.'));
  if (numeric.length > 1) {
    space.push(F.checkbox('Keep one parameter below another', !!c.pair, (on) => { c.pair = on ? { a: numeric[0][0], b: numeric[1][0] } : null; rerender(); }, { hint: 'Skips combinations such as a fast window longer than the slow one.' }));
    if (c.pair) space.push(F.select('Lower parameter', 'pair.a', numeric, { wide: false }), F.select('Higher parameter', 'pair.b', numeric, { wide: false }));
  }

  const chosen = opt.samplers.find((s) => s.name === c.sampler);
  const objectives = [...opt.metrics, ...opt.losses];
  if (!objectives.includes(c.objective)) objectives.push(c.objective);
  const search = [
    F.select('Sampler', 'sampler', opt.samplers.map((s) => [s.name, samplerLabel(s.name)]), { wide: true, hint: chosen ? chosen.summary : null, onSet: () => rerender() }),
    F.input('Trials', 'trials', { kind: 'int', min: 1, max: lim.opt_max_trials, hint: `Backtests to run, at most ${fmtInt(lim.opt_max_trials)} in the app.` }),
    F.input('Parallel workers', 'workers', { kind: 'int', min: 1, max: lim.opt_max_workers, hint: 'Separate processes. The result is the same with any number.' }),
    F.select('Objective', 'objective', objectives.map((n) => [n, objectiveLabel(n)]), { wide: true, hint: 'Higher is better; metrics where lower is better are flipped for you.' }),
    F.input('Minimum trades', 'min_trades', { kind: 'int', min: 1, optional: true, placeholder: 'No minimum', hint: 'Parameter sets with fewer trades are discarded.' }),
    F.input('Seed', 'seed', { kind: 'int', min: 0 }),
  ];

  const walkOn = !!c.walk;
  const walk = [F.checkbox('Walk forward', walkOn, (on) => { c.walk = on ? { train: 252, test: 63, step: 63, anchored: false, purge: 0, embargo: 0 } : null; rerender(); },
    { hint: 'Searches each train window, then scores the chosen parameters on the test window that follows. Uses fewer trials per window.' })];
  if (walkOn) walk.push(
    F.input('Train window', 'walk.train', { kind: 'int', min: 2, unit: 'bars' }), F.input('Test window', 'walk.test', { kind: 'int', min: 1, unit: 'bars' }),
    F.input('Step', 'walk.step', { kind: 'int', min: 1, unit: 'bars' }),
    F.bool('Expanding train window', 'walk.anchored', { hint: 'The train window starts at the first bar and grows, instead of sliding.', wide: false }),
    F.input('Purge', 'walk.purge', { kind: 'int', min: 0, unit: 'bars', optional: true, def: 0, hint: 'Bars dropped from the end of each train window.' }),
    F.input('Embargo', 'walk.embargo', { kind: 'int', min: 0, unit: 'bars', optional: true, def: 0, hint: 'Bars left between train and test.' }));

  const studyOn = !!c.study;
  const study = [F.checkbox('Count every trial in a study', studyOn, (on) => { c.study = on ? 'app-optimize' : ''; rerender(); },
    { hint: 'The study keeps every trial in the workspace, so the deflated Sharpe ratio and the probability of overfitting use the true number of tries.' })];
  if (studyOn) study.push(F.input('Study name', 'study', { wide: true, hint: 'Letters, digits, spaces, dots, dashes and underscores. An existing name adds to that study.' }));

  return [
    group('Run', [F.input('Title', 'title', { wide: true })]),
    group('Backtest to optimise', back),
    group('Search space', space),
    group('Search', search),
    group('Walk-forward validation', walk, { collapsible: true, open: walkOn, summary: walkOn ? 'On' : 'Off' }),
    group('Study', study, { collapsible: true, open: studyOn, summary: studyOn ? 'On' : 'Off' }),
  ];
}
const SAMPLER_NAMES = { grid: 'Grid', random: 'Random', lhs: 'Latin hypercube', tpe: 'TPE (Parzen estimators)', gp: 'Gaussian process', hyperband: 'Hyperband', genetic: 'Genetic', cmaes: 'CMA-ES', halving: 'Successive halving' };
const samplerLabel = (n) => SAMPLER_NAMES[n] || humanize(n);
function describeOptimize(c) {
  const lim = S.catalog.limits, items = [];
  const space = c.space || [];
  items.push(space.length ? `Searches ${space.map(dimText).join('; ')}.` : 'Nothing to search yet: add a parameter.');
  if (c.pair) items.push(`Combinations where ${optLabel(c.pair.a).toLowerCase()} is not below ${optLabel(c.pair.b).toLowerCase()} are skipped.`);
  const s = S.catalog.optimize.samplers.find((x) => x.name === c.sampler);
  const sizes = space.map(dimLevels);
  const grid = sizes.every((x) => x != null) && space.length ? sizes.reduce((a, b) => a * b, 1) : null;
  items.push(`${samplerLabel(c.sampler)} sampler: ${s ? s.summary : ''}${c.sampler === 'grid' && grid ? ` This grid has ${fmtInt(grid)} combinations${grid > c.trials ? `, more than the ${fmtInt(c.trials)} trials, so only part of it runs` : ''}.` : ''}`);
  items.push(`Runs up to ${plural(c.trials || 0, 'trial')} on ${plural(c.workers || 1, 'worker')}, maximising ${objectiveLabel(c.objective).toLowerCase()}${c.min_trades ? `, discarding sets with fewer than ${plural(c.min_trades, 'trade')}` : ''}, seed ${fmtVal(c.seed ?? 0)}.`);
  if (c.walk) {
    const span = regimeSpan(c.config);
    const w = c.walk, folds = span ? Math.floor((span.bars - w.train - (w.embargo || 0) - w.test) / w.step) + 1 : null;
    items.push(`Walk-forward: searches ${plural(w.train, 'bar')} of training, then tests the winner on the next ${plural(w.test, 'bar')}, stepping ${plural(w.step, 'bar')}${w.anchored ? ' with a growing train window' : ''}${w.purge ? `, purging ${w.purge}` : ''}${w.embargo ? `, with a ${w.embargo}-bar embargo` : ''}. The test windows never influence the choice.`);
    if (folds != null && folds > 0) items.push(`That is about ${plural(folds, 'fold')} and ${fmtInt(folds * (c.trials || 0))} backtests${folds * (c.trials || 0) > lim.opt_max_work ? `, above the app\u2019s limit of ${fmtInt(lim.opt_max_work)}: lower the trials or widen the test window` : ''}.`);
  }
  items.push(c.study ? `Every trial is recorded in the study \u201c${c.study}\u201d, so its deflated Sharpe ratio counts them all.` : 'No study: the trials are not recorded. Turn on a study to measure how much the search itself flatters the best result.');
  items.push(`Stops after ${fmtInt(lim.opt_max_seconds)} seconds even if trials remain.`);
  return { title: `Optimize ${stratLabel(getPath(c, 'config.strategy.name'))} parameters`, items, after: 'The best parameters are a statement about this data. Treat them as in-sample until a walk-forward run confirms them.' };
}
/** The dashboard carries the run statement; this adds what only the study knows. */
function optimizeLead(r) {
  const s = r.summary, out = [];
  if (s.study) {
    const dsr = s.study.deflated_sharpe;
    out.push(h('p', { class: 'prose', style: 'margin-bottom: var(--sp-3)', text: `Study \u201c${s.study.name}\u201d now counts ${plural(s.study.n_trials, 'trial')}${dsr != null ? `; the deflated Sharpe ratio is ${fmtNum(dsr, 2)}` : ''}. The best result is ${VERDICTS[s.study.verdict] || s.study.verdict}.` }));
  }
  if (s.timed_out) out.push(h('p', { class: 'prose', style: 'margin-bottom: var(--sp-3)', text: `The ${fmtInt(S.catalog.limits.opt_max_seconds)}-second limit stopped the search early, so fewer trials ran than asked.` }));
  return out;
}
const optimizePage = (box, intent) => configPage(box, intent, {
  key: 'optimize', title: 'Optimize', noun: 'optimization', action: 'Run optimization', busy: 'Running optimization',
  lede: 'Search strategy and exit parameters with a chosen sampler, optionally validating walk-forward, and count every trial.',
  path: '/api/optimize', body: optimizeBody, exports: [{ label: 'Download report', path: '/api/optimize/html', suffix: '' }],
  defaults: () => optimizeFrom((S.pages.backtest && S.pages.backtest.cfg) || DEFAULT_BACKTEST()),
  presets: () => ({
    'Current Backtest settings': optimizeFrom((S.pages.backtest && S.pages.backtest.cfg) || DEFAULT_BACKTEST()),
    'SMA crossover demo': optimizeFrom(DEFAULT_BACKTEST()),
    'SMA crossover with exits': { ...optimizeFrom({ ...DEFAULT_BACKTEST(), exits: { stop_loss_pct: 0.05 } }), title: 'Optimize SMA crossover and its stop loss', space: [newDim('fast', DEFAULT_BACKTEST()), newDim('slow', DEFAULT_BACKTEST()), newDim('exits.stop_loss_pct', DEFAULT_BACKTEST())], pair: { a: 'fast', b: 'slow' } },
    'Walk-forward demo': { ...optimizeFrom(DEFAULT_BACKTEST()), title: 'Walk-forward SMA crossover', trials: 12, walk: { train: 504, test: 126, step: 126, anchored: false, purge: 0, embargo: 0 } },
  }),
  form: optimizeForm, describe: describeOptimize, lead: optimizeLead,
  actions: (r) => [
    h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => go('backtest', { config: { ...clone(r.summary.best_config), title: `${r.summary.walk_forward ? 'Latest fold' : 'Best'} parameters` } }) }, r.summary.walk_forward ? 'Open latest fold in Backtest' : 'Open best in Backtest'),
    h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => download(new Blob([JSON.stringify(r.summary.best_config, null, 2)], { type: 'application/json' }), 'vietquant-best-config.json') }, 'Download best configuration'),
  ],
  headline: (r) => (r.summary.walk_forward ? `Out-of-sample Sharpe ${fmtNum(r.summary.oos_sharpe, 2)}, ${plural(r.summary.folds, 'fold')}` : `Best ${r.summary.objective} ${fmtNum(r.summary.best_score, 2)}, ${plural(r.summary.n_trials, 'trial')}`),
});

// ---------------------------------------------------------------- factor lab page
const DEFAULT_FACTOR = () => ({
  title: 'Momentum-to-volatility factor', mode: 'eval',
  expression: 'CSRank(Mean($close, 5) / Mean($close, 20) - 1)', label: '',
  data: { synthetic: { symbols: VN_SYMBOLS.slice(), periods: 750, seed: 5 } },
  quantiles: 5, horizons: [1, 5, 21],
  study: 'factor-mining', proposer: 'grammar_random', seed: 0, rounds: 10, batch: 8, depth: 3, metric: 'rank_ic', horizon: 1, min_names: 5, top: 10,
});
const METRIC_NAMES = { rank_ic: 'Rank IC', ic_ir: 'IC information ratio', sharpe: 'Long-short Sharpe' };
const PROPOSER_NAMES = { grammar_random: 'Random from the grammar', mutate: 'Mutate the best so far' };
function factorBody(c) {
  const out = { title: c.title, data: c.data };
  if (c.groups && Object.keys(c.groups).length) out.groups = c.groups;
  if (c.mode === 'mine') {
    Object.assign(out, { study: c.study, proposer: c.proposer, seed: c.seed, rounds: c.rounds, batch: c.batch, depth: c.depth, metric: c.metric, horizon: c.horizon, min_names: c.min_names, top: c.top });
    if (c.holdout) out.holdout = c.holdout;
  } else {
    Object.assign(out, { expression: c.expression, quantiles: c.quantiles, horizons: c.horizons });
    if (c.label) out.label = c.label;
  }
  return out;
}
const parseGroups = (raw) => {
  const out = {};
  for (const part of raw.split(/[,;\n]+/).map((x) => x.trim()).filter(Boolean)) {
    const m = part.match(/^([^:\s]+)\s*:\s*(\S.*)$/);
    if (!m) return null;
    out[m[1]] = m[2].trim();
  }
  return out;
};
function factorForm(F, st, rerender) {
  const c = st.cfg, cat = S.catalog.factor, lim = S.catalog.limits;
  const mine = c.mode === 'mine';
  const check = (label) => async (raw) => {
    const r = await apiJson('/api/factor/validate', { method: 'POST', body: { expression: raw, label } });
    return r.ok ? { note: `Valid. ${r.lookahead ? `Looks ${plural(r.lookahead, 'bar')} ahead. ` : r.lookback == null ? 'Uses all earlier bars. ' : `Needs ${plural(r.lookback, 'bar')} of history. `}Reads ${r.fields.map((f) => '$' + f).join(', ') || 'no fields'}.` } : { message: r.message };
  };
  const modes = F.seg('Mode', [
    ['Evaluate an expression', !mine, () => { c.mode = 'eval'; rerender(); F.changed(); }],
    ['Mine expressions', mine, () => { c.mode = 'mine'; rerender(); F.changed(); }],
  ]);
  const groups = F.input('Groups', 'groups', {
    kind: 'text', optional: true, wide: true, placeholder: 'VCB:bank, BID:bank, HPG:steel',
    hint: 'Optional. Symbol:group pairs, for IC by sector.',
    enc: parseGroups, dec: (g) => Object.entries(g).map(([k, v]) => `${k}:${v}`).join(', '),
    valid: (raw) => (parseGroups(raw) ? null : 'Write pairs such as VCB:bank, separated by commas.'),
  });
  const universe = group('Universe', universeFields(F, c, rerender, { bars: [120, 5000], defaults: DEFAULT_FACTOR().data }));
  if (!mine) {
    return [
      group('Run', [F.input('Title', 'title', { wide: true }), modes]),
      group('Expression', [
        F.area('Expression', 'expression', { rows: 3, remote: check(false), hint: 'Qlib-style, for example Mean($close, 5) / Mean($close, 20) - 1. Fields are $open, $high, $low, $close and $volume. The server checks it as you type.' }),
        F.area('Label expression', 'label', { rows: 2, optional: true, remote: check(true), hint: 'What the factor should predict. Empty uses the forward return over each period below. A label may look ahead, such as Ref($close, -5) / $close - 1; then give one period, the bars it looks ahead.' }),
      ]),
      universe,
      group('Evaluation', [
        F.input('Quantiles', 'quantiles', { kind: 'int', min: 2, max: 10, hint: 'Needs at least this many symbols.' }),
        F.input('Periods', 'horizons', { kind: 'text', unit: 'bars', hint: 'Forward return horizons, comma separated, up to 5.', enc: (r) => listEnc(r).map(Number), dec: (v) => v.join(', '), valid: (raw) => (listEnc(raw).length <= 5 && listEnc(raw).every((x) => /^\d+$/.test(x) && Number(x) >= 1 && Number(x) <= 252) ? null : 'Enter whole numbers from 1 to 252, up to five, separated by commas.') }),
        groups,
      ]),
    ];
  }
  const prop = cat.proposers.find((p) => p.name === c.proposer), met = cat.metrics.find((m) => m.name === c.metric);
  return [
    group('Run', [F.input('Title', 'title', { wide: true }), modes]),
    universe,
    group('Search', [
      F.input('Study', 'study', { wide: true, hint: 'Counts every expression tried, so the verdict deflates for the whole search. An existing name adds to that study.' }),
      F.select('Proposer', 'proposer', cat.proposers.map((p) => [p.name, PROPOSER_NAMES[p.name] || humanize(p.name)]), { wide: true, hint: prop ? prop.summary : null }),
      F.select('Score by', 'metric', cat.metrics.map((m) => [m.name, METRIC_NAMES[m.name] || humanize(m.name)]), { wide: true, hint: met ? met.summary : null }),
      F.input('Rounds', 'rounds', { kind: 'int', min: 1, max: lim.factor_max_candidates }), F.input('Proposals per round', 'batch', { kind: 'int', min: 1, max: 16 }),
      F.input('Expression depth', 'depth', { kind: 'int', min: 1, max: 4, hint: 'Deeper expressions combine more operators.' }),
      F.input('Forward return', 'horizon', { kind: 'int', min: 1, max: 60, unit: 'bars' }),
      F.input('Minimum symbols per date', 'min_names', { kind: 'int', min: 3, max: 64 }), F.input('Leaderboard size', 'top', { kind: 'int', min: 1, max: 25 }),
      F.input('Holdout', 'holdout', { kind: 'num', min: 0.05, max: 0.5, optional: true, placeholder: 'None', hint: 'Share of the last bars kept out of the search; the top expressions are re-scored on it.' }),
      F.input('Seed', 'seed', { kind: 'int', min: 0 }),
    ]),
    group('Groups', [groups], { collapsible: true, open: !!c.groups, summary: c.groups ? 'On' : 'Off' }),
  ];
}
function describeFactor(c) {
  const lim = S.catalog.limits;
  if (c.mode === 'mine') {
    const n = (c.rounds || 0) * (c.batch || 0);
    const items = [
      `Data: ${dataText(c.data)}.`,
      `${PROPOSER_NAMES[c.proposer] || c.proposer}: proposes ${plural(c.batch || 0, 'expression')} per round for ${plural(c.rounds || 0, 'round')}, about ${fmtInt(n)} in all${n > lim.factor_max_candidates ? `, above the app\u2019s limit of ${fmtInt(lim.factor_max_candidates)}` : ''}.`,
      `Each is scored by ${(METRIC_NAMES[c.metric] || c.metric).toLowerCase()} against the next ${plural(c.horizon || 1, 'bar')}\u2019s return, needing ${c.min_names || 5} symbols per date.${c.holdout ? ` The last ${fmtPct(c.holdout, 0)} of bars is held out and used to re-score the best.` : ''}`,
      `Every valid new expression is recorded in the study \u201c${c.study || ''}\u201d. Its verdict, adjusted for all of them, is shown with the result.`,
    ];
    return { title: 'Mine factor expressions', items, after: 'The best of many random expressions looks good by chance; the study verdict says whether it still does after counting every try.' };
  }
  const items = [`Data: ${dataText(c.data)}.`, `Expression: ${c.expression || 'none yet'}.`,
    c.label ? `Predicts the label ${c.label}.` : `Predicts the forward return over ${(c.horizons || []).join(', ')} ${(c.horizons || []).length === 1 && c.horizons[0] === 1 ? 'bar' : 'bars'}.`,
    `Sorts symbols into ${plural(c.quantiles || 0, 'quantile')} each date and reports the information coefficient, quantile returns, turnover and decay.${c.groups ? ' Adds IC by group.' : ''}`];
  return { title: 'Evaluate a factor', items };
}
function factorLead(r, cfg) {
  const s = r.summary;
  if (cfg.mode !== 'mine') return [];
  const rows = r.leaderboard, holdout = rows.some((x) => x.holdout_ic != null);
  const best = rows[0];
  const dsr = s.deflated_sharpe;
  const out = [
    statement(best
      ? `Scored ${plural(s.n_recorded, 'new expression')}. The best, ${best.expr}, has ${(METRIC_NAMES[s.metric] || s.metric).toLowerCase()} ${fmtNum(best.score, 3)}. Study \u201c${s.study}\u201d now counts ${plural(s.n_trials, 'trial')}: its best result is ${VERDICTS[s.verdict] || s.verdict}${dsr != null ? ` (deflated Sharpe ${fmtNum(dsr, 2)})` : ''}.`
      : `No expression scored. ${plural(s.n_invalid, 'proposal')} could not be evaluated; try more rounds or a lower minimum symbols per date.`),
    h('p', { class: 'fine', style: 'margin-top: 0', text: 'A leaderboard of random expressions always has a best one. The verdict says whether that best one beats what chance would pick from this many tries.' }),
    provenance(`${s.proposer} \u00b7 seed ${fmtVal(cfg.seed ?? 0)} \u00b7 ${plural(s.rounds, 'round')} \u00b7 ${fmtInt(s.n_recorded)} recorded, ${fmtInt(s.n_duplicates)} repeats, ${fmtInt(s.n_invalid)} invalid`),
  ];
  for (const note of s.notes || []) out.push(h('p', { class: 'fine', style: 'margin: 0 0 var(--sp-2)', text: note }));
  if (rows.length) {
    out.push(h('h2', { class: 'section-title', text: 'Leaderboard' }), h('div', { class: 'tbl-wrap', style: 'margin-bottom: var(--sp-5)' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { class: 'n', text: 'Rank' }), h('th', { text: 'Expression' }), ['Score', 'Mean IC', 'IC ratio', 'Sharpe', 'Deflated Sharpe'].map((t) => h('th', { class: 'n', text: t })), holdout ? h('th', { class: 'n', text: 'Holdout IC' }) : null, h('th', { class: 'acts', text: '' }))),
      h('tbody', {}, rows.map((x) => h('tr', {}, h('td', { class: 'n', text: fmtInt(x.rank) }), h('td', { class: 'wrap mono', text: x.expr }),
        numCell(x.score), numCell(x.ic_mean), numCell(x.ic_ir, 2), numCell(x.sharpe, 2), numCell(x.dsr, 2), holdout ? numCell(x.holdout_ic) : null,
        h('td', { class: 'acts' }, h('button', { class: 'btn btn-small', type: 'button', onclick: () => go('factor', { config: { ...clone(cfg), mode: 'eval', expression: x.expr, title: 'Factor ' + x.expr.slice(0, 40) } }) }, 'Evaluate'))))))));
    if (r.payload) out.push(h('h2', { class: 'section-title', text: 'Best expression' }));
  }
  return out;
}
const factorPage = (box, intent) => configPage(box, intent, {
  key: 'factor', title: 'Factor lab', lede: 'Write a factor expression and read its information coefficient and quantile returns, or mine expressions with every try counted.',
  noun: (c) => (c.mode === 'mine' ? 'factor search' : 'factor evaluation'), action: (c) => (c.mode === 'mine' ? 'Mine expressions' : 'Evaluate factor'), busy: (c) => (c.mode === 'mine' ? 'Mining expressions' : 'Evaluating factor'),
  path: (c) => (c.mode === 'mine' ? '/api/factor/mine' : '/api/factor/eval'), body: factorBody,
  exports: [{ label: 'Download report', path: (c) => (c.mode === 'mine' ? '/api/factor/mine/html' : '/api/factor/eval/html'), suffix: '' }],
  defaults: DEFAULT_FACTOR,
  presets: () => ({
    'Momentum factor': DEFAULT_FACTOR(),
    'Mean reversion factor': { ...DEFAULT_FACTOR(), title: 'Short-term reversal', expression: 'CSRank(-($close / Ref($close, 5) - 1))' },
    'Mining demo': { ...DEFAULT_FACTOR(), title: 'Mine expressions', mode: 'mine' },
  }),
  form: factorForm, describe: describeFactor, lead: factorLead,
  headline: (r) => (r.leaderboard ? `${plural(r.summary.n_recorded, 'expression')} scored, ${String(r.summary.verdict).replace('_', ' ')}` : `Mean IC ${fmtNum(r.summary.mean_ic, 3)}, spread ${fmtPct(r.summary.spread)}`),
});

// ---------------------------------------------------------------- portfolio page
const DEFAULT_PORTFOLIO = () => ({
  title: 'Minimum variance, eight VN names', data: { synthetic: { symbols: VN_SYMBOLS.slice(0, 8), periods: 750, seed: 5 } },
  method: 'min_variance', measure: 'cvar', objective: 'min_risk', covariance: 'ledoit_wolf', lookback: 252,
  constraints: { max_weight: 0.3 }, allocation: { cash: '1000000000', lot_size: 100, method: 'greedy' },
});
const METHOD_NAMES = { min_variance: 'Minimum variance', mean_risk: 'Mean-risk', risk_parity: 'Risk parity', hrp: 'Hierarchical risk parity', herc: 'HERC', nco: 'Nested clustered optimisation' };
const MEASURE_NAMES = {
  cvar: 'CVaR, the average of the worst 5% of days', mad: 'Mean absolute deviation', cdar: 'CDaR, the average of the deepest drawdowns', semi_mad: 'Semi mean absolute deviation',
  variance: 'Variance', std: 'Standard deviation', semi_variance: 'Semi-variance', worst: 'Worst day', mdd: 'Maximum drawdown', add: 'Average drawdown', ulcer: 'Ulcer index',
  gmd: 'Gini mean difference', evar: 'Entropic value at risk', flpm: 'First lower partial moment', slpm: 'Second lower partial moment',
};
const parseGroupLines = (raw) => {
  const out = {};
  for (const line of raw.split('\n').map((x) => x.trim()).filter(Boolean)) {
    const m = line.match(/^([^:]+):\s*([^<]+?)\s*<=?\s*(\d+(?:\.\d+)?)\s*%?$/);
    if (!m) return null;
    const symbols = m[2].split(/[\s,;]+/).filter(Boolean);
    if (!symbols.length || Number(m[3]) <= 0 || Number(m[3]) > 100) return null;
    out[m[1].trim()] = { symbols, max: trimNum(Number(m[3]) / 100) };
  }
  return out;
};
function portfolioForm(F, st, rerender) {
  const c = st.cfg, cat = S.catalog.portfolio, lim = S.catalog.limits;
  c.constraints ??= {};
  const method = cat.methods.find((m) => m.name === c.method);
  const needsCons = ['min_variance', 'mean_risk'].includes(c.method);
  const fields = [
    F.select('Method', 'method', cat.methods.map((m) => [m.name, METHOD_NAMES[m.name] || humanize(m.name)]), { wide: true, hint: method ? method.summary : null, onSet: () => rerender() }),
  ];
  if (c.method === 'mean_risk') fields.push(
    F.select('Risk measure', 'measure', cat.measures.map((m) => [m, MEASURE_NAMES[m] || humanize(m)]), { wide: true, hint: 'Measured on the historical daily returns of the lookback below.' }),
    F.select('Goal', 'objective', [['min_risk', 'Lowest risk'], ['ratio', 'Best return per unit of risk']], { wide: true }));
  fields.push(
    F.select('Covariance estimator', 'covariance', cat.covariance.map((m) => [m, humanize(m)]), { wide: true, hint: c.method === 'mean_risk' ? 'Mean-risk weights come from scenarios; the estimator still drives the risk contributions and the volatility frontier.' : 'Estimates how the assets move together.' }),
    F.input('Lookback', 'lookback', { kind: 'int', min: 30, max: lim.portfolio_max_lookback, unit: 'days', hint: 'Most recent daily returns used.' }),
    F.input('Periods per year', 'periods_per_year', { kind: 'int', min: 1, optional: true, def: 252 }));
  const cons = [
    F.input('Max weight', 'constraints.max_weight', { kind: 'num', unit: '%', min: 1, max: 100, optional: true, placeholder: 'No limit', enc: pctNumber.enc, dec: pctNumber.dec, hint: needsCons ? 'Cap on any one asset.' : 'Applies to minimum variance and mean-risk only.' }),
    F.input('Max assets', 'constraints.max_assets', { kind: 'int', min: 1, max: lim.portfolio_max_symbols, optional: true, placeholder: 'No limit', hint: needsCons ? 'Holds at most this many names.' : 'Applies to minimum variance and mean-risk only.' }),
    F.area('Group limits', 'constraints.groups', {
      rows: 3, optional: true, placeholder: 'banks: VCB, BID, CTG <= 40',
      hint: 'One group per line: name, a colon, symbols, then <= and a maximum share in percent.',
      enc: parseGroupLines, dec: (g) => Object.entries(g).map(([k, v]) => `${k}: ${v.symbols.join(', ')} <= ${trimNum(v.max * 100)}`).join('\n'),
      valid: (raw) => (parseGroupLines(raw) ? null : 'Write lines such as banks: VCB, BID <= 40, with a maximum from 0 to 100.'),
    }),
  ];
  const lots = !!c.allocation;
  const alloc = [F.checkbox('Round to whole lots', lots, (on) => { c.allocation = on ? { cash: '1000000000', lot_size: 100, method: 'greedy' } : undefined; rerender(); },
    { hint: 'Turns the weights into shares you could buy, at the last close, with the cash and lot size below.' })];
  if (lots) alloc.push(
    F.input('Cash to invest', 'allocation.cash', { kind: 'dec', min: 0 }), F.input('Lot size', 'allocation.lot_size', { kind: 'int', min: 1, unit: 'shares' }),
    F.select('Rounding', 'allocation.method', cat.allocation_methods.map((m) => [m, { greedy: 'Greedy: fast, close to the target', lp: 'Linear programme: rounds the whole set together', exact: 'Exact search: smallest gap, slowest' }[m] || m]), { wide: true }));
  return [
    group('Run', [F.input('Title', 'title', { wide: true })]),
    group('Universe', universeFields(F, c, rerender, { bars: [120, 5000], defaults: DEFAULT_PORTFOLIO().data })),
    group('Method', fields),
    group('Constraints', cons),
    group('Whole-lot allocation', alloc, { collapsible: true, open: lots, summary: lots ? 'On' : 'Off' }),
  ];
}
function describePortfolio(c) {
  const mname = METHOD_NAMES[c.method] || c.method;
  const items = [`Data: ${dataText(c.data)}; the last ${plural(c.lookback || 0, 'daily return')}.`,
    c.method === 'mean_risk' ? `${mname}: ${c.objective === 'ratio' ? 'the best return per unit of' : 'the lowest'} ${(MEASURE_NAMES[c.measure] || c.measure).toLowerCase()}, on historical scenarios.` : `${mname}, with the ${humanize(c.covariance).toLowerCase()} covariance estimator.`];
  const k = c.constraints || {};
  const bits = [k.max_weight && `no asset above ${fmtVal(trimNum(k.max_weight * 100))}%`, k.max_assets && `at most ${plural(k.max_assets, 'asset')}`, k.groups && Object.keys(k.groups).length && `${plural(Object.keys(k.groups).length, 'group limit')}`].filter(Boolean);
  items.push(bits.length ? `Constraints: ${bits.join(', ')}. Long only, fully invested.` : 'Long only, fully invested, no other constraints.');
  items.push('Compares the result with an equal-weight portfolio and draws the efficient frontier, risk contributions and the asset tree.');
  if (c.allocation) items.push(`Rounds the weights to whole lots of ${fmtInt(c.allocation.lot_size)} shares with ${fmtNum(Number(c.allocation.cash), 0)} in cash, at the last close.`);
  return { title: `Allocate with ${mname.toLowerCase()}`, items, after: 'Weights are estimated from past returns; they describe the sample, not the future.' };
}
function portfolioTrail(r) {
  const a = r.allocation;
  if (!a) return [];
  return [h('h2', { class: 'section-title', text: 'Whole-lot allocation' }),
    h('p', { class: 'prose', style: 'margin-bottom: var(--sp-3)', text: `${fmtNum(Number(a.spent), 0)} of ${fmtNum(Number(a.cash), 0)} is spent, ${fmtNum(Number(a.leftover), 0)} is left over, and the rounded weights differ from the target by ${fmtPct(a.tracking_gap)} of the cash in total.${a.optimal ? '' : ' The rounding is not proven the closest possible.'}` }),
    h('div', { class: 'tbl-wrap', style: 'margin-bottom: var(--sp-5)' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { text: 'Symbol' }), ['Last close', 'Lots', 'Shares', 'Value', 'Target weight', 'Held weight'].map((t) => h('th', { class: 'n', text: t })))),
      h('tbody', {}, a.rows.map((x) => h('tr', {}, h('td', { text: x.symbol }), numCell(x.price, 2), numCell(x.lots, 0), numCell(x.shares, 0), numCell(Number(x.notional), 0), h('td', { class: 'n', text: fmtPct(x.target_weight, 1) }), h('td', { class: 'n', text: fmtPct(x.weight, 1) }))))))];
}
const portfolioPage = (box, intent) => configPage(box, intent, {
  key: 'portfolio', title: 'Portfolio', noun: 'optimization', action: 'Optimize portfolio', busy: 'Optimizing portfolio',
  lede: 'Allocate across a universe with covariance-based or scenario-based methods, constraints and whole-lot rounding.',
  path: '/api/portfolio', exports: [{ label: 'Download report', path: '/api/portfolio/html', suffix: '' }],
  defaults: DEFAULT_PORTFOLIO,
  presets: () => ({
    'Minimum variance': DEFAULT_PORTFOLIO(),
    'CVaR with a sector cap': { ...DEFAULT_PORTFOLIO(), title: 'Minimum CVaR with a bank cap', method: 'mean_risk', measure: 'cvar', constraints: { max_weight: 0.35, groups: { banks: { symbols: ['VCB', 'BID', 'CTG'], max: 0.5 } } } },
    'Hierarchical risk parity': { ...DEFAULT_PORTFOLIO(), title: 'Hierarchical risk parity', method: 'hrp', constraints: {} },
  }),
  form: portfolioForm, describe: describePortfolio, trail: portfolioTrail,
  headline: (r) => `${METHOD_NAMES[r.summary.method] || r.summary.method}, volatility ${fmtPct(r.summary.volatility)}`,
});

// ---------------------------------------------------------------- tick-level page
const DEFAULT_HFT = () => ({
  title: 'Market maker on a synthetic tape',
  data: { source: 'synthetic', seed: 7, duration_s: 60, initial_price: '100.00', depth: 10, snapshot_interval_ms: 10, feed_latency_ns: 1000000 },
  asset: { symbol: 'SIM', tick_size: '0.01', lot_size: '1' },
  strategy: { name: 'market_maker', half_spread_ticks: 2, qty_lots: 1, max_position: 5, interval_ns: 100000000, skew_ticks_per_lot: 0.5, post_only: true },
  latency: { model: 'constant', entry_ns: 1000000, response_ns: 1000000 },
  queue: 'risk_averse', queueFn: 'power', queueN: 1, exchange: 'no_partial',
  fees: { maker_bps: '-1', taker_bps: '3' }, initial_cash: '0', record_interval_ns: 1000000000,
});
const LATENCY_DEFAULTS = { constant: { entry_ns: 1000000, response_ns: 1000000 }, feed: { mul_entry: 4, mul_resp: 3, window_ns: 1000000000 }, cubic: { min_entry_ns: 500000, seed: 1 } };
const LATENCY_NAMES = { constant: 'Constant', feed: 'Follows the feed', cubic: 'Cubic with jitter' };
const QUEUE_NAMES = { risk_averse: 'Risk averse', front: 'Front', strict: 'Strict', prob: 'Probabilistic', l3: 'Level 3 FIFO' };
const EXCHANGE_NAMES = { no_partial: 'No partial fills', partial: 'Partial fills', partial_capped: 'Partial fills, capped' };
function hftBody(c) {
  const out = clone(c);
  delete out.queueFn; delete out.queueN;
  out.queue = c.queue === 'prob' ? { model: 'prob', fn: c.queueFn || 'power', n: c.queueN || 1 } : c.queue;
  if (c.data.source === 'csv') out.data = { source: 'csv', file: c.data.file };
  return out;
}
function hftForm(F, st, rerender) {
  const c = st.cfg, cat = S.catalog.hft, lim = S.catalog.limits;
  const tape = c.data.source === 'csv';
  if (tape && !c.data.file) { const first = S.files[0]; if (first) c.data.file = first.name; }
  const info = (list, name) => (list.find((x) => x.name === name) || {}).summary;
  const data = [F.seg('Tape', [
    ['Synthetic', !tape, () => { if (tape) { c.data = DEFAULT_HFT().data; rerender(); F.changed(); } }],
    ['Workspace tape', tape, () => { if (!tape) { c.data = { source: 'csv', file: S.files.length ? S.files[0].name : '' }; rerender(); F.changed(); } }],
  ])];
  if (tape) {
    data.push(S.files.length
      ? F.select('Tape file', 'data.file', S.files.map((f) => [f.name, f.name]), { wide: true, hint: 'A CSV with columns kind, exch_ts, local_ts, side, price, qty, order_id. Its tick and lot size must match the instrument below.', onSet: () => F.changed() })
      : prose('No CSV files are in the workspace. Copy a tape file into the workspace folder, then reload this page.'));
  } else {
    data.push(
      F.input('Duration', 'data.duration_s', { kind: 'num', min: 1, max: lim.hft_max_duration_s, unit: 's' }), F.input('Seed', 'data.seed', { kind: 'int', min: 0 }),
      F.input('Initial price', 'data.initial_price', { kind: 'dec', min: 0 }), F.input('Depth', 'data.depth', { kind: 'int', min: 1, max: lim.hft_max_depth, unit: 'levels' }),
      F.input('Snapshot every', 'data.snapshot_interval_ms', { kind: 'int', min: lim.hft_min_snapshot_ms, max: 60000, unit: 'ms' }),
      F.input('Feed delay', 'data.feed_latency_ns', { kind: 'num', min: 0, unit: 'ms', enc: msNs.enc, dec: msNs.dec, hint: 'How late the strategy sees each event.' }));
  }
  const instrument = [F.input('Symbol', 'asset.symbol'), F.input('Tick size', 'asset.tick_size', { kind: 'dec', min: 0 }), F.input('Lot size', 'asset.lot_size', { kind: 'dec', min: 0 })];
  const mm = [
    F.input('Half spread', 'strategy.half_spread_ticks', { kind: 'num', min: 0, unit: 'ticks', hint: 'Quotes sit this far from the mid price.' }),
    F.input('Quote size', 'strategy.qty_lots', { kind: 'int', min: 1, unit: 'lots' }),
    F.input('Max position', 'strategy.max_position', { kind: 'int', min: 1, unit: 'lots' }),
    F.input('Quote every', 'strategy.interval_ns', { kind: 'num', min: 1, unit: 'ms', enc: msNs.enc, dec: msNs.dec }),
    F.input('Inventory skew', 'strategy.skew_ticks_per_lot', { kind: 'num', min: 0, unit: 'ticks per lot', hint: 'Quotes move away from the side that would add to the position.' }),
    F.checkbox('Post only', c.strategy.post_only !== false, (on) => { c.strategy.post_only = on; }, { hint: 'A quote that would cross the book is rejected instead of taking liquidity.' }),
  ];
  const lat = c.latency || (c.latency = { model: 'constant' });
  const latency = [F.select('Latency model', 'latency.model', Object.keys(LATENCY_NAMES).map((m) => [m, LATENCY_NAMES[m]]), {
    wide: true, hint: info(cat.latencies, lat.model), onSet: (v) => { c.latency = { model: v, ...clone(LATENCY_DEFAULTS[v]) }; rerender(); },
  })];
  if (lat.model === 'constant') latency.push(F.input('Order entry delay', 'latency.entry_ns', { kind: 'num', min: 0, unit: 'ms', enc: msNs.enc, dec: msNs.dec }), F.input('Response delay', 'latency.response_ns', { kind: 'num', min: 0, unit: 'ms', enc: msNs.enc, dec: msNs.dec }));
  if (lat.model === 'feed') latency.push(F.input('Entry delay', 'latency.mul_entry', { kind: 'num', min: 0, unit: '\u00d7 feed delay' }), F.input('Response delay', 'latency.mul_resp', { kind: 'num', min: 0, unit: '\u00d7 feed delay' }),
    F.input('Window', 'latency.window_ns', { kind: 'num', min: 1, unit: 'ms', enc: msNs.enc, dec: msNs.dec, hint: 'How far back the feed delay is measured.' }));
  if (lat.model === 'cubic') latency.push(F.input('Minimum entry delay', 'latency.min_entry_ns', { kind: 'num', min: 0, unit: 'ms', enc: msNs.enc, dec: msNs.dec }), F.input('Seed', 'latency.seed', { kind: 'int', min: 0 }));
  const fill = [
    F.select('Queue model', 'queue', cat.queues.map((q) => [q.name, QUEUE_NAMES[q.name] || humanize(q.name)]), { wide: true, hint: info(cat.queues, c.queue), onSet: () => rerender() }),
    ...(c.queue === 'prob' ? [F.select('Probability rule', 'queueFn', ['power', 'power2', 'power3', 'log', 'log2'].map((x) => [x, x]), {}), F.input('Exponent n', 'queueN', { kind: 'num', min: 0.01 })] : []),
    F.select('Exchange model', 'exchange', cat.exchanges.map((q) => [q.name, EXCHANGE_NAMES[q.name] || humanize(q.name)]), { wide: true, hint: info(cat.exchanges, c.exchange) }),
  ];
  const fees = [
    F.input('Maker fee', 'fees.maker_bps', { kind: 'dec', unit: 'bps', optional: true, def: 0, hint: 'Negative is a rebate.' }), F.input('Taker fee', 'fees.taker_bps', { kind: 'dec', unit: 'bps', optional: true, def: 0 }),
    F.input('Sell tax', 'fees.sell_tax_bps', { kind: 'dec', min: 0, unit: 'bps', optional: true, def: 0 }), F.input('Fee per lot', 'fees.per_lot', { kind: 'dec', min: 0, optional: true, def: 0 }),
    F.input('Starting cash', 'initial_cash', { kind: 'dec', min: 0 }),
    F.input('Record equity every', 'record_interval_ns', { kind: 'num', min: 10, unit: 'ms', enc: msNs.enc, dec: msNs.dec }),
  ];
  return [
    group('Run', [F.input('Title', 'title', { wide: true })]), group('Market data', data), group('Instrument', instrument), group('Market maker', mm),
    group('Latency', latency), group('Fills', fill), group('Fees and recording', fees, { collapsible: true, open: false, summary: 'Advanced' }),
  ];
}
function describeHft(c) {
  const cat = S.catalog.hft, s = c.strategy || {}, d = c.data || {};
  const sum = (list, n) => ((list.find((x) => x.name === n) || {}).summary || '');
  const ms = (ns) => `${fmtNum(ns / 1e6, ns % 1e6 ? 2 : 0)}\u00a0ms`;
  const items = [d.source === 'csv' ? `Replays the tape ${d.file || '(choose a file)'} from the workspace.` : `Replays ${fmtVal(d.duration_s || 0)}\u00a0s of a synthetic Hawkes order-flow tape, seed ${fmtVal(d.seed ?? 0)}, with a ${ms(d.feed_latency_ns || 0)} feed delay.`,
    `A market maker quotes ${plural(s.qty_lots || 0, 'lot')} each side at the mid price \u00b1 ${fmtVal(s.half_spread_ticks)} ticks every ${ms(s.interval_ns || 0)}, up to ${plural(s.max_position || 0, 'lot')} of inventory${s.post_only === false ? '' : ', post only'}.`,
    `Orders take ${c.latency && c.latency.model === 'constant' ? `${ms(c.latency.entry_ns || 0)} to reach the exchange and ${ms(c.latency.response_ns || 0)} to come back` : `${(LATENCY_NAMES[(c.latency || {}).model] || 'modelled').toLowerCase()} latency`}.`,
    `Queue: ${sum(cat.queues, c.queue)} Exchange: ${sum(cat.exchanges, c.exchange)}`];
  return { title: 'Replay a tape with a market maker', items, after: 'Fills depend on the queue, latency and exchange models you choose. They are simulations, not a record of what an exchange would have done.' };
}
const hftPage = (box, intent) => configPage(box, intent, {
  key: 'hft', title: 'Tick-level', noun: 'tick-level run', action: 'Run tick-level backtest', busy: 'Running tick-level backtest',
  lede: 'Replay a tape with queue position, order latency and exchange fill models, quoting with a market maker.',
  path: '/api/hft', body: hftBody, exports: [{ label: 'Download report', path: '/api/hft/html', suffix: '' }],
  defaults: DEFAULT_HFT,
  presets: () => ({
    Default: DEFAULT_HFT(),
    'Slow connection': { ...DEFAULT_HFT(), title: 'Market maker with 20 ms latency', latency: { model: 'constant', entry_ns: 20000000, response_ns: 20000000 } },
    'Probabilistic queue': { ...DEFAULT_HFT(), title: 'Market maker with a probabilistic queue', queue: 'prob', queueFn: 'power2', queueN: 2, exchange: 'partial' },
  }),
  form: hftForm, describe: describeHft,
  headline: (r) => `${plural(r.summary.fills, 'fill')}, P&L ${fmtNum(r.summary.pnl, 2)}`,
});

// ---------------------------------------------------------------- world data page
const PIT_INFO = {
  vintage: ['Vintage', 'The provider states when this value was published or revised.'],
  release: ['Release', 'A sourced release calendar gives the date it became public.'],
  captured: ['Captured', 'First seen by one of our fetches, so it is point in time only from that fetch on.'],
  estimated: ['Estimated', 'Period end plus a typical publication lag. Approximate.'],
};
const PIT_ORDER = ['vintage', 'release', 'captured', 'estimated'];
const pitLabel = (p) => (PIT_INFO[p] ? PIT_INFO[p][0] : humanize(p || 'unknown'));
const pitBadge = (p) => h('span', { class: 'pit pit-' + p, title: PIT_INFO[p] ? PIT_INFO[p][1] : '' }, h('i', { class: 'pit-dot', 'aria-hidden': 'true' }), pitLabel(p));
function pitMark(pit, x, y, r = 3.5) {
  const cls = 'pit-mk pit-' + pit;
  if (pit === 'release') return svg('rect', { class: cls, x: x - r, y: y - r, width: 2 * r, height: 2 * r });
  if (pit === 'captured') return svg('rect', { class: cls, x: x - r, y: y - r, width: 2 * r, height: 2 * r, transform: `rotate(45 ${x} ${y})` });
  return svg('circle', { class: cls, cx: x, cy: y, r });
}
const pitLegend = (counts) => h('ul', { class: 'pit-legend', 'aria-label': 'How each value was dated' }, PIT_ORDER.map((p) => h('li', { title: PIT_INFO[p][1] },
  svg('svg', { class: 'pit-key', viewBox: '0 0 12 12', width: 12, height: 12, 'aria-hidden': 'true' }, pitMark(p, 6, 6, 3.5)),
  h('span', { text: PIT_INFO[p][0] }), counts && counts[p] ? h('span', { class: 'faint num', text: fmtInt(counts[p]) }) : null)));
const fmtAt = (s) => (s || '').replace('T', ' ').replace(/:\d\dZ$/, ' UTC');
const fmtDay = (s) => (s || '').slice(0, 10);
const nfv = new Map();
function fmtValue(v) {
  const n = Number(v);
  if (v == null || v === '' || !Number.isFinite(n)) return 'n/a';
  const d = Math.abs(n) >= 1000 ? 0 : Math.abs(n) >= 10 ? 2 : 4;
  if (!nfv.has(d)) nfv.set(d, new Intl.NumberFormat('en-US', { maximumFractionDigits: d }));
  return (n < 0 ? MINUS : '') + nfv.get(d).format(Math.abs(n));
}
const DAY_MS = 86400000;
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function periodSpan(period, endIso) {
  const end = Date.parse(endIso + 'T00:00:00Z') + DAY_MS;
  const y = Number(period.slice(0, 4));
  let start;
  if (/^\d{4}$/.test(period)) start = Date.UTC(y, 0, 1);
  else if (/-S[12]$/.test(period)) start = Date.UTC(y, period.endsWith('S1') ? 0 : 6, 1);
  else if (/-Q[1-4]$/.test(period)) start = Date.UTC(y, (Number(period.slice(-1)) - 1) * 3, 1);
  else if (/^\d{4}-\d\d$/.test(period)) start = Date.UTC(y, Number(period.slice(5, 7)) - 1, 1);
  else start = end - DAY_MS;
  return [start, end];
}
function niceTicks(lo, hi, n = 5) {
  if (lo === hi) { lo -= 1; hi += 1; }
  const raw = (hi - lo) / n, mag = 10 ** Math.floor(Math.log10(raw)), f = raw / mag;
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toFixed(12)));
  return out;
}
function timeBands(t0, t1, maxN) {
  const out = [];
  const y0 = new Date(t0).getUTCFullYear(), y1 = new Date(t1 - 1).getUTCFullYear();
  if (y1 - y0 >= 1) {
    const years = y1 - y0 + 1;
    const step = [1, 2, 5, 10, 20, 25, 50, 100].find((s) => Math.ceil(years / s) <= maxN) || 100;
    for (let y = Math.floor(y0 / step) * step; y <= y1; y += step) out.push({ a: Date.UTC(y, 0, 1), b: Date.UTC(y + step, 0, 1), label: String(y) });
  } else {
    const m0 = new Date(t0).getUTCMonth(), m1 = new Date(t1 - 1).getUTCMonth();
    const count = m1 - m0 + 1;
    const step = count <= maxN ? 1 : count <= maxN * 3 ? 3 : 6;
    for (let m = Math.floor(m0 / step) * step; m <= m1; m += step) out.push({ a: Date.UTC(y0, m, 1), b: Date.UTC(y0, m + step, 1), label: MONTHS[m] + ' ' + String(y0).slice(2) });
  }
  return out;
}

/**
 * Line chart of dated points, as SVG that follows the theme through CSS classes. Each point is drawn
 * where its period sits on a calendar axis and carries the shape of its PIT kind. `spec`: lines
 * [{label, cls, points: [{t0, t1, y, row}]}], onHover(point|null), onPick(point), label.
 */
function lineChart(host, spec) {
  let hover = -1, picked = null, ro = null;
  const main = spec.lines[0].points;
  const all = spec.lines.flatMap((l) => l.points);
  const wrap = h('div', { class: 'wc' });
  host.replaceChildren(wrap);
  function draw() {
    const W = Math.max(260, Math.floor(wrap.clientWidth || 640)), H = W < 520 ? 250 : 330;
    const m = { l: 56, r: 14, t: 12, b: 50 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    const t0 = Math.min(...all.map((p) => p.t0)), t1 = Math.max(...all.map((p) => p.t1));
    let lo = Math.min(...all.map((p) => p.y)), hi = Math.max(...all.map((p) => p.y));
    const pad = (hi - lo || Math.abs(hi) || 1) * 0.06;
    lo -= pad; hi += pad;
    const yt = niceTicks(lo, hi, H < 280 ? 4 : 5);
    lo = Math.min(lo, yt[0]); hi = Math.max(hi, yt[yt.length - 1]);
    const X = (t) => m.l + ((t - t0) / (t1 - t0 || 1)) * pw, Y = (v) => m.t + (1 - (v - lo) / (hi - lo || 1)) * ph;
    const px = (p) => X((p.t0 + p.t1) / 2);
    const g = svg('svg', { class: 'wc-svg', viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', tabindex: '0', 'aria-label': spec.label });
    for (const v of yt) {
      g.append(svg('line', { class: 'wc-grid' + (v === 0 ? ' zero' : ''), x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }),
        svg('text', { class: 'wc-tick', x: m.l - 8, y: Y(v) + 4, 'text-anchor': 'end' }, fmtValue(v)));
    }
    for (const b of timeBands(t0, t1, Math.max(2, Math.floor(pw / 56)))) {
      const a = Math.max(t0, b.a), z = Math.min(t1, b.b);
      if (a >= z) continue;
      if (b.a >= t0) g.append(svg('line', { class: 'wc-band', x1: X(a), x2: X(a), y1: m.t, y2: m.t + ph + 4 }));
      if (X(z) - X(a) >= 26) g.append(svg('text', { class: 'wc-tick', x: (X(a) + X(z)) / 2, y: m.t + ph + 18, 'text-anchor': 'middle' }, b.label));
    }
    g.append(svg('line', { class: 'wc-axis', x1: m.l, x2: W - m.r, y1: m.t + ph, y2: m.t + ph }));
    for (const line of spec.lines) {
      const d = line.points.map((p, i) => (i ? 'L' : 'M') + px(p).toFixed(1) + ' ' + Y(p.y).toFixed(1)).join('');
      g.append(svg('path', { class: 'wc-line ' + line.cls, d }));
    }
    if (main.length <= 160) {
      for (const line of spec.lines) for (const p of line.points) g.append(pitMark(p.row.pit, px(p), Y(p.y), line === spec.lines[0] ? 3.5 : 2.5));
    }
    const stripY = m.t + ph + 30;
    g.append(svg('text', { class: 'wc-tick', x: m.l - 8, y: stripY + 4, 'text-anchor': 'end' }, 'Dated'));
    const bw = Math.max(1.5, Math.min(6, pw / (main.length || 1) - 0.5));
    for (const p of main) g.append(svg('rect', { class: 'pit-mk pit-' + p.row.pit, x: px(p) - bw / 2, y: stripY - 5, width: bw, height: 10 }));
    const cur = hover >= 0 ? main[hover] : null;
    if (cur) g.append(svg('line', { class: 'wc-cursor', x1: px(cur), x2: px(cur), y1: m.t, y2: m.t + ph }), svg('circle', { class: 'wc-ring', cx: px(cur), cy: Y(cur.y), r: 7 }));
    if (picked) {
      const p = main.find((q) => q.row.period === picked);
      if (p) g.append(svg('circle', { class: 'wc-ring picked', cx: px(p), cy: Y(p.y), r: 9 }));
    }
    const at = (clientX) => {
      const box = g.getBoundingClientRect(), x = ((clientX - box.left) / (box.width || 1)) * W;
      let best = 0;
      for (let i = 1; i < main.length; i++) if (Math.abs(px(main[i]) - x) < Math.abs(px(main[best]) - x)) best = i;
      return best;
    };
    const set = (i) => { if (i !== hover) { hover = i; draw(); spec.onHover(i >= 0 ? main[i] : null); } };
    g.addEventListener('pointermove', (e) => set(at(e.clientX)));
    g.addEventListener('pointerleave', () => { if (document.activeElement !== g) set(-1); });
    g.addEventListener('click', (e) => { const i = at(e.clientX); picked = main[i].row.period; hover = i; draw(); spec.onHover(main[i]); spec.onPick(main[i]); });
    g.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); set(Math.max(0, Math.min(main.length - 1, (hover < 0 ? main.length : hover) + (e.key === 'ArrowLeft' ? -1 : 1)))); g.focus(); }
      else if (e.key === 'Enter' && hover >= 0) { e.preventDefault(); picked = main[hover].row.period; draw(); spec.onPick(main[hover]); g.focus(); }
    });
    const hadFocus = wrap.contains(document.activeElement);
    wrap.replaceChildren(g);
    if (hadFocus) g.focus();
  }
  draw();
  if (window.ResizeObserver) {
    let last = wrap.clientWidth;
    ro = new ResizeObserver(() => { if (wrap.clientWidth !== last) { last = wrap.clientWidth; draw(); } });
    ro.observe(wrap);
  }
  return { pick(period) { picked = period; draw(); }, destroy() { if (ro) ro.disconnect(); } };
}

function rankBars(rows, unit) {
  const top = rows.filter((r) => Number.isFinite(Number(r.value))).sort((a, b) => Number(b.value) - Number(a.value)).slice(0, 30);
  if (!top.length) return h('p', { class: 'faint', text: 'Nothing to rank yet.' });
  const vals = top.map((r) => Number(r.value));
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), span = hi - lo || 1;
  const pct = (v) => ((v - lo) / span) * 100, zero = pct(0);
  return h('div', { class: 'bars rank', role: 'img', 'aria-label': `Countries ranked by value${unit ? ' in ' + unit : ''}: ` + top.slice(0, 5).map((r) => `${r.name} ${fmtValue(r.value)}`).join(', ') + (top.length > 5 ? ' and more' : '') },
    top.map((r, i) => h('div', { class: 'bar-row' },
      h('span', { class: 'bar-label', title: r.name }, r.area),
      h('span', { class: 'bar-track' },
        h('span', { class: 'bar-fill pit-fill pit-' + r.pit, style: `left:${Math.min(zero, pct(vals[i]))}%;width:${Math.max(0.5, Math.abs(pct(vals[i]) - zero))}%` }),
        h('span', { class: 'bar-zero', style: `left:${zero}%` })),
      h('span', { class: 'bar-val num', text: fmtValue(r.value) }))));
}

function worldPage(box) {
  const st = (S.pages.world ??= {
    provider: '', query: '', results: null, sid: '', asOf: '', strict: false, history: false, period: null,
    preset: 'asean', custom: '', concept: '', pAsOf: '', pStrict: false, sort: { key: 'value', dir: -1 }, job: null,
  });
  const env = { providers: [], stored: [], concepts: null, presets: [], status: null };
  let alive = true, timer = null, chart = null, view = null, panel = null, searching = false;
  const put = (node, ...kids) => node.replaceChildren(...kids.flat().filter((k) => k != null && k !== false));
  const control = (id, label, node, hint) => h('div', { class: 'field' }, h('label', { class: 'lab', for: id, text: label }), node, hint ? h('span', { class: 'hint', text: hint }) : null);
  const errorBlock = (title, message) => h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), title), h('p', { text: message }));

  const jobBox = h('section', { class: 'job', 'aria-label': 'Fetch progress', hidden: true });
  const asOfNote = h('p', { class: 'fine wd-asof', text: 'An as-of date means 00:00 UTC on that day. Leave it empty for the latest values, which can include revisions that were not public at earlier dates.' });

  // ---- find a series
  const provSel = h('select', { id: 'wd-provider' });
  const queryIn = h('input', { id: 'wd-query', type: 'search', placeholder: 'GDP, inflation, unemployment\u2026', autocomplete: 'off', spellcheck: 'false', maxlength: '200' });
  const searchBtn = h('button', { class: 'btn btn-primary', type: 'button' }, 'Search');
  const provInfo = h('p', { class: 'fine wd-prov' });
  const resultsBox = h('div', { class: 'wd-results', 'aria-live': 'polite' });
  const provider = () => env.providers.find((p) => p.name === provSel.value);
  function renderProvider() {
    const p = provider();
    if (!p) { provInfo.replaceChildren(); return; }
    st.provider = p.name;
    const access = !p.requires_key ? 'No key needed.' : p.key_present ? `Uses ${p.env.join(' and ')} from your environment.` : `Needs an API key: set ${p.env.join(' and ')} in your environment and restart \`vietquant app\`.`;
    put(provInfo, p.coverage + ' ', h('b', { class: p.requires_key && !p.key_present ? 'neg' : null, text: access }), ' ',
      p.verified ? `Checked live: ${p.verified}. ` : 'Not checked against the live service. ',
      p.terms_url ? h('a', { href: p.terms_url, target: '_blank', rel: 'noopener noreferrer', text: 'Terms' }) : null);
  }
  async function search() {
    const q = queryIn.value.trim();
    if (!provSel.value) return;
    if (!q) { queryIn.setAttribute('aria-invalid', 'true'); queryIn.focus(); return; }
    queryIn.removeAttribute('aria-invalid');
    st.query = q;
    searching = true;
    searchBtn.disabled = true; searchBtn.setAttribute('aria-busy', 'true'); searchBtn.replaceChildren(h('span', { class: 'spin' }), 'Search');
    resultsBox.replaceChildren(h('p', { class: 'faint', text: `Searching ${provider().title}\u2026` }));
    try {
      st.results = await apiJson('/api/world/search', { method: 'POST', body: { provider: provSel.value, query: q, limit: 50 } });
    } catch (err) {
      st.results = { error: err.message };
    } finally {
      searching = false;
      searchBtn.disabled = false; searchBtn.removeAttribute('aria-busy'); searchBtn.replaceChildren('Search');
    }
    renderResults();
  }
  function renderResults() {
    const r = st.results;
    if (!r) {
      resultsBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: 'Search a provider by keyword, for example \u201cGDP\u201d or \u201cinflation\u201d, then press Fetch on a result to keep it in your store.' }),
        h('p', {}, 'Every value is saved with the time it became known, so later views show what was public then. The same store is used by ', h('span', { class: 'mono', text: 'vietquant macro' }), '.')));
      return;
    }
    if (r.error) { resultsBox.replaceChildren(errorBlock('The search did not finish', r.error)); return; }
    if (!r.series.length) { resultsBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: `${provider() ? provider().title : 'The provider'} has no series matching \u201c${r.query}\u201d. Try a shorter or more general word.` }))); return; }
    const stored = new Set(env.stored.map((m) => m.id));
    resultsBox.replaceChildren(h('p', { class: 'faint', style: 'margin-bottom: var(--sp-2)', text: `${plural(r.series.length, 'result')} for \u201c${r.query}\u201d.` }),
      h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
        h('thead', {}, h('tr', {}, ['Series', 'Title', 'Freq.', 'Area', 'Unit', ''].map((t, i) => h('th', { class: i === 5 ? 'acts' : null, text: t })))),
        h('tbody', {}, r.series.map((m) => h('tr', {},
          h('td', { class: 'file', text: m.id }), h('td', { class: 'wrap', text: m.title }), h('td', { text: m.frequency }), h('td', { text: m.area }), h('td', { class: 'wrap', text: m.unit }),
          h('td', { class: 'acts' },
            stored.has(m.id) ? h('button', { class: 'btn btn-small', type: 'button', onclick: () => showSeries(m.id) }, 'View') : null,
            h('button', { class: 'btn btn-small', type: 'button', 'aria-label': `Fetch ${m.id}`, onclick: () => startJob('/api/world/fetch', { series: [m.id] }) }, stored.has(m.id) ? 'Fetch again' : 'Fetch'))))))));
  }

  // ---- jobs
  function renderJob() {
    const j = st.job;
    jobBox.hidden = !j;
    if (!j) return;
    const running = j.status === 'running';
    const failed = j.rows.filter((r) => r.status === 'failed');
    const pct = j.total ? Math.round((100 * j.done) / j.total) : 0;
    const summary = j.status === 'failed' ? 'Stopped.' : `${plural(j.ok, 'series', 'series')} stored${j.failed ? `, ${j.failed} failed` : ''} in ${fmtNum(j.seconds, 1)}\u00a0s.`;
    put(jobBox,
      h('div', { class: 'job-head' }, running ? h('span', { class: 'spin', 'aria-hidden': 'true' }) : icon(j.status === 'failed' || failed.length ? 'alert' : 'check'), h('b', { text: j.title }),
        h('span', { class: 'muted', role: 'status', text: running ? `${fmtInt(j.done)} of ${fmtInt(j.total)} done` : summary }),
        running ? null : h('button', { class: 'btn btn-small btn-quiet', type: 'button', onclick: () => { st.job = null; renderJob(); } }, 'Dismiss')),
      running ? h('div', { class: 'meter', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': String(j.total), 'aria-valuenow': String(j.done), 'aria-label': j.title }, h('span', { style: `width:${pct}%` })) : null,
      j.error ? h('p', { class: 'neg', role: 'alert', text: j.error }) : null,
      failed.length ? h('ul', { class: 'job-fails' }, failed.slice(0, 40).map((r) => h('li', {}, h('span', { class: 'mono', text: r.label }), ' ', r.message || r.detail || 'failed'))) : null,
      failed.length > 40 ? h('p', { class: 'faint', text: `and ${failed.length - 40} more.` }) : null);
  }
  async function startJob(path, body) {
    try {
      st.job = await apiJson(path, { method: 'POST', body });
    } catch (err) {
      toast(err.message);
      return;
    }
    renderJob();
    announce(st.job.title);
    poll();
  }
  function poll() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      if (!alive || !st.job) return;
      try { st.job = await apiJson('/api/world/job?id=' + encodeURIComponent(st.job.id)); } catch (err) { st.job = { ...st.job, status: 'failed', error: err.message }; }
      if (!alive) return;
      renderJob();
      if (st.job.status === 'running') { poll(); return; }
      announce(st.job.status === 'failed' ? 'The fetch stopped.' : 'The fetch finished.');
      await loadStored();
      renderResults();
      if (st.job.kind === 'fetch') {
        const first = st.job.rows.find((r) => r.status === 'ok');
        if (first && !st.sid) st.sid = first.series_id;
        fillSeriesSelect();
        if (first && st.sid === first.series_id) loadView();
      } else loadPanel();
    }, 600);
  }

  // ---- series
  const serSel = h('select', { id: 'wd-series' });
  const serAsOf = h('input', { id: 'wd-asof', type: 'date' });
  const serStrict = h('input', { id: 'wd-strict', type: 'checkbox' });
  const modeSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Lines to draw' });
  const exportLink = h('a', { class: 'btn', role: 'button' }, 'Export CSV');
  const serBox = h('div', { class: 'wd-series', 'aria-live': 'polite' });
  function fillSeriesSelect() {
    serSel.replaceChildren(...env.stored.map((m) => h('option', { value: m.id, text: `${m.id} \u2013 ${m.title}`.slice(0, 90) })));
    if (!env.stored.some((m) => m.id === st.sid)) st.sid = env.stored.length ? env.stored[0].id : '';
    serSel.value = st.sid;
    serSel.disabled = !env.stored.length;
  }
  function renderModes() {
    modeSeg.replaceChildren(...[[false, 'As-of values'], [true, 'First release vs latest']].map(([v, l]) => h('button', { type: 'button', 'aria-pressed': String(st.history === v), onclick: () => { st.history = v; renderModes(); renderSeries(); } }, l)));
  }
  function seriesQuery() {
    const q = new URLSearchParams({ id: st.sid });
    if (st.asOf) q.set('as_of', st.asOf);
    if (st.strict) q.set('strict', '1');
    return q;
  }
  function renderExport() {
    if (!st.sid || !view) { exportLink.removeAttribute('href'); exportLink.setAttribute('aria-disabled', 'true'); return; }
    const q = seriesQuery();
    if (st.history) q.set('revisions', '1');
    exportLink.href = '/api/world/series/export?' + q;
    exportLink.removeAttribute('aria-disabled');
  }
  async function loadView() {
    chart && chart.destroy(); chart = null; view = null;
    renderExport();
    if (!st.sid) { renderSeries(); return; }
    serBox.replaceChildren(h('p', { class: 'faint', text: 'Reading the store\u2026' }));
    const sid = st.sid;
    try {
      const v = await apiJson('/api/world/series/view?' + seriesQuery());
      if (!alive || sid !== st.sid) return;
      view = v;
    } catch (err) {
      if (!alive) return;
      serBox.replaceChildren(errorBlock('This series could not be shown', err.message));
      return;
    }
    st.period = null;
    renderExport();
    renderSeries();
  }
  function renderSeries() {
    chart && chart.destroy(); chart = null;
    if (!env.stored.length) {
      serBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: 'No series are stored yet.' }), h('p', {}, 'Search a provider above and press Fetch on a result. It appears here with its full history of revisions.')));
      return;
    }
    if (!view) return;
    const v = view, m = v.meta;
    if (!v.rows.length) {
      serBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: v.as_of ? `Nothing in ${m.id} was public at ${fmtAt(v.as_of)}.` : `${m.id} has no values.` }),
        h('p', { text: v.as_of ? 'Clear the date, or pick a later one, to see values. The first value in the store became known after this date.' : 'Fetch it again from the search results.' })));
      return;
    }
    const unit = m.unit ? m.unit + (m.scale ? ` (\u00d710^${m.scale})` : '') : 'no unit';
    const mk = (row) => { const [t0, t1] = periodSpan(row.period, row.period_end); return { t0, t1, y: Number(row.value), row }; };
    const lines = [{ label: 'Latest visible', cls: 'wc-latest', points: v.rows.map(mk) }];
    if (st.history) lines.push({ label: 'First release', cls: 'wc-first', points: v.first.map(mk) });
    const readout = h('p', { class: 'wd-readout mono', role: 'status' }, 'Hover, tap or use the arrow keys on the chart to read a point. Press Enter to list its revisions.');
    const revBox = h('div', { class: 'wd-revs' });
    const hostEl = h('div', { class: 'wd-chart' });
    const counts = v.pit;
    const keyLine = h('ul', { class: 'pit-legend line-legend', 'aria-label': 'Lines' }, lines.map((l) => h('li', {}, svg('svg', { class: 'line-key', viewBox: '0 0 24 8', width: 24, height: 8, 'aria-hidden': 'true' }, svg('path', { class: 'wc-line ' + l.cls, d: 'M0 4H24' })), h('span', { text: l.label }))));
    const revised = st.history ? `${fmtInt(v.revised)} of ${plural(v.rows.length, 'period')} were revised after first release.` : null;
    const caption = v.look_ahead
      ? 'Showing the latest values. Some may have been revised after the dates you test; set an as-of date to see only what was public then.'
      : `Showing what was public at ${fmtAt(v.as_of)}${v.strict ? ', ignoring estimated dates' : ''}.`;
    serBox.replaceChildren(
      h('p', { class: 'statement', text: `${m.title}` }),
      h('p', { class: 'mono faint', style: 'margin-bottom: var(--sp-3)', text: [m.id, m.frequency, unit, m.area, m.seasonal].filter(Boolean).join(' \u00b7 ') }),
      h('p', { class: v.look_ahead ? 'note-block' : 'faint', style: 'margin-bottom: var(--sp-3)' }, v.look_ahead ? h('b', { text: 'Look-ahead' }) : null, caption + (revised ? ' ' + revised : ''),
        v.truncated ? ` Showing the latest ${fmtInt(v.rows.length)} of ${fmtInt(v.total)} periods.` : ''),
      h('div', { class: 'wd-legends' }, keyLine, pitLegend(counts)),
      hostEl, readout, revBox,
      h('details', { class: 'wd-details' }, h('summary', { text: 'Values as a table' }), valuesTable(v, (period) => showRevisions(period))),
      h('details', { class: 'wd-details', ontoggle: (e) => { if (e.target.open && !e.target.dataset.loaded) { e.target.dataset.loaded = '1'; loadFetches(e.target); } } }, h('summary', { text: 'Fetch log' })));
    async function showRevisions(period) {
      st.period = period;
      revBox.replaceChildren(h('p', { class: 'faint', text: `Reading revisions of ${period}\u2026` }));
      try {
        const r = await apiJson(`/api/world/series/revisions?id=${encodeURIComponent(st.sid)}&period=${encodeURIComponent(period)}`);
        if (!alive || st.period !== period) return;
        revBox.replaceChildren(h('h3', { class: 'section-title', text: `Revisions of ${period}` }),
          h('p', { class: 'faint', style: 'margin-bottom: var(--sp-2)', text: r.rows.length > 1 ? `${plural(r.rows.length, 'value')} stored. Each row is what a reader saw from that moment on.` : 'Only one value is stored for this period; no revision has been seen.' }),
          h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
            h('thead', {}, h('tr', {}, ['Known from', 'Value', 'Dated by', 'Revision'].map((t, i) => h('th', { class: i === 1 ? 'n' : null, text: t })))),
            h('tbody', {}, r.rows.map((x) => h('tr', {}, h('td', { class: 'num', text: fmtAt(x.available_at) }), h('td', { class: 'n', text: x.value }), h('td', {}, pitBadge(x.pit)), h('td', { class: 'mono', text: x.revision || '' })))))));
      } catch (err) { revBox.replaceChildren(errorBlock('Revisions could not be read', err.message)); }
    }
    chart = lineChart(hostEl, {
      lines, label: `${m.title}: ${plural(v.rows.length, 'period')}, ${fmtDay(v.rows[0].period_end)} to ${fmtDay(v.rows[v.rows.length - 1].period_end)}`,
      onHover: (p) => {
        readout.textContent = p ? `${p.row.period}  ${fmtValue(p.row.value)}${m.unit ? ' ' + m.unit : ''}  ${pitLabel(p.row.pit)}, known from ${fmtAt(p.row.available_at)}${p.row.revisions > 1 ? `, revision ${p.row.revisions} of ${p.row.revisions}` : ''}` : readout.textContent;
      },
      onPick: (p) => showRevisions(p.row.period),
    });
    if (st.period) { chart.pick(st.period); showRevisions(st.period); }
  }
  function valuesTable(v, onRevs) {
    const rows = v.rows.slice(-200).reverse();
    return h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, ['Period', 'Value', 'Known from', 'Dated by', 'Revisions'].map((t, i) => h('th', { class: i === 1 || i === 4 ? 'n' : null, text: t })))),
      h('tbody', {}, rows.map((r) => h('tr', {}, h('td', { class: 'num', text: r.period }), h('td', { class: 'n', text: r.value }), h('td', { class: 'num', text: fmtAt(r.available_at) }), h('td', {}, pitBadge(r.pit)),
        h('td', { class: 'n' }, r.revisions > 1 ? h('button', { class: 'linkish', type: 'button', 'aria-label': `Show the ${r.revisions} revisions of ${r.period}`, onclick: () => onRevs(r.period) }, String(r.revisions)) : '1'))))));
  }
  async function loadFetches(details) {
    try {
      const r = await apiJson('/api/world/series/fetches?id=' + encodeURIComponent(st.sid));
      details.append(h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
        h('thead', {}, h('tr', {}, ['Fetched', 'Source', 'Points', 'New', 'Revised', 'Unchanged', 'Content hash'].map((t, i) => h('th', { class: i >= 2 && i <= 5 ? 'n' : null, text: t })))),
        h('tbody', {}, r.fetches.slice().reverse().map((f) => h('tr', {}, h('td', { class: 'num', text: fmtAt(f.fetched_at) }), h('td', { text: f.source }), h('td', { class: 'n', text: fmtInt(f.points) }), h('td', { class: 'n', text: fmtInt(f.new_periods) }), h('td', { class: 'n', text: fmtInt(f.revisions) }), h('td', { class: 'n', text: fmtInt(f.unchanged) }), h('td', { class: 'mono', title: f.content_hash, text: f.content_hash.slice(0, 12) })))))));
    } catch (err) { details.append(errorBlock('The fetch log could not be read', err.message)); }
  }
  function showSeries(id) {
    st.sid = id;
    fillSeriesSelect();
    loadView();
    serSel.scrollIntoView({ block: 'start' });
  }

  // ---- region panel
  const conSel = h('select', { id: 'wd-concept' });
  const regSel = h('select', { id: 'wd-region' });
  const customIn = h('input', { id: 'wd-custom', type: 'text', placeholder: 'VNM, THA, SGP or ASEAN', autocomplete: 'off', spellcheck: 'false' });
  const customField = control('wd-custom', 'Countries or groups', customIn, 'ISO3 codes or group names, comma separated.');
  const pAsOf = h('input', { id: 'wd-pasof', type: 'date' });
  const pStrict = h('input', { id: 'wd-pstrict', type: 'checkbox' });
  const showBtn = h('button', { class: 'btn btn-primary', type: 'button' }, 'Show panel');
  const syncBtn = h('button', { class: 'btn', type: 'button' }, 'Fetch this region');
  const panelExport = h('a', { class: 'btn', role: 'button' }, 'Export CSV');
  const panelBox = h('div', { class: 'wd-panel', 'aria-live': 'polite' });
  function areasOf() {
    if (st.preset === 'custom') return listEnc(st.custom.toUpperCase().replace(/\s+/g, ',')).join(',');
    const p = env.presets.find((x) => x.id === st.preset);
    return p ? p.areas.join(',') : '';
  }
  function panelQuery() {
    const q = new URLSearchParams({ concept: st.concept, areas: areasOf() });
    if (st.pAsOf) q.set('as_of', st.pAsOf);
    if (st.pStrict) q.set('strict', '1');
    return q;
  }
  function syncControls() {
    customField.hidden = st.preset !== 'custom';
    const ready = !!(env.concepts && env.concepts.available && st.concept);
    showBtn.disabled = !ready; syncBtn.disabled = !ready;
    if (ready && panel) panelExport.href = '/api/world/panel/export?' + panelQuery();
    else panelExport.removeAttribute('href');
    panelExport.setAttribute('aria-disabled', String(!(ready && panel && panel.rows.length)));
    if (!(ready && panel && panel.rows.length)) panelExport.removeAttribute('href');
  }
  async function loadPanel() {
    panel = null;
    syncControls();
    if (!env.concepts || !env.concepts.available) { renderPanel(); return; }
    if (!st.concept) { renderPanel(); return; }
    const areas = areasOf();
    if (!areas) { panelBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: 'Type at least one ISO3 country code or a group name such as ASEAN.' }))); return; }
    panelBox.replaceChildren(h('p', { class: 'faint', text: 'Reading the store\u2026' }));
    try {
      const p = await apiJson('/api/world/panel?' + panelQuery());
      if (!alive) return;
      panel = p;
    } catch (err) {
      if (!alive) return;
      panelBox.replaceChildren(errorBlock('The panel could not be built', err.message));
      return;
    }
    syncControls();
    renderPanel();
  }
  function sortedRows(rows) {
    const { key, dir } = st.sort;
    const val = (r) => (key === 'value' ? Number(r.value) : String(r[key] ?? ''));
    return rows.slice().sort((a, b) => {
      const x = val(a), y = val(b);
      const c = typeof x === 'number' ? (x - y || 0) : x.localeCompare(y);
      return c * dir || a.name.localeCompare(b.name);
    });
  }
  function renderPanel() {
    if (!env.concepts) return;
    if (!env.concepts.available) {
      panelBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: 'Concept panels are not part of this build, so there is nothing to rank by country yet.' }), h('p', {}, 'You can still fetch and chart single series above, and read them with ', h('span', { class: 'mono', text: 'vietquant macro panel' }), '.')));
      return;
    }
    if (!panel) return;
    const p = panel, c = p.coverage;
    if (!p.rows.length) {
      panelBox.replaceChildren(h('div', { class: 'empty-state' },
        h('p', { text: p.as_of ? `No country has a ${p.concept.title} value that was public at ${fmtAt(p.as_of)}.` : `No stored series covers ${p.concept.title} for this region yet.` }),
        h('p', {}, 'Press \u201cFetch this region\u201d to take the first working source for each country (up to 60 countries at a time), or fetch single series in the search above.'),
        p.as_of ? h('p', { text: 'If you expected values, clear the as-of date: fetches made after it are not visible then.' }) : null));
      return;
    }
    const unit = p.concept.unit;
    const share = c.estimated_share == null ? 'n/a' : fmtPct(c.estimated_share, 0);
    const cols = [['name', 'Country'], ['value', 'Value' + (unit ? ` (${unit})` : ''), 'n'], ['period', 'Period'], ['available_at', 'Known from'], ['pit', 'Dated by'], ['series_id', 'Source']];
    const rows = sortedRows(p.rows);
    put(panelBox,
      h('p', { class: 'statement', text: `${p.concept.title}: ${plural(c.countries, 'country', 'countries')} of ${fmtInt(c.requested)}` }),
      h('p', { class: 'wd-cover', text: `${share} of values have an estimated date. Oldest period ${c.oldest_period || 'n/a'}, newest ${c.newest_period || 'n/a'}. ${p.look_ahead ? 'Latest view (look-ahead).' : 'As of ' + fmtAt(p.as_of) + '.'}` }),
      p.missing.length ? h('p', { class: 'faint', style: 'margin-top: var(--sp-1)' }, `No value for ${p.missing.length > 14 ? p.missing.slice(0, 14).join(', ') + ` and ${p.missing.length - 14} more` : p.missing.join(', ')}.`) : null,
      p.notes.length ? h('p', { class: 'faint', text: p.notes.join(' ') }) : null,
      h('div', { class: 'wd-legends' }, pitLegend(null)),
      h('div', { class: 'wd-panel-grid' },
        h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
          h('thead', {}, h('tr', {}, cols.map(([key, label, cls]) => h('th', { class: cls || null, 'aria-sort': st.sort.key === key ? (st.sort.dir > 0 ? 'ascending' : 'descending') : 'none' },
            h('button', { class: 'sortbtn', type: 'button', onclick: () => { st.sort = { key, dir: st.sort.key === key ? -st.sort.dir : (key === 'value' ? -1 : 1) }; renderPanel(); } }, label, st.sort.key === key ? h('span', { 'aria-hidden': 'true', text: st.sort.dir > 0 ? '\u2191' : '\u2193' }) : null))))),
          h('tbody', {}, rows.map((r) => h('tr', {}, h('td', { class: 'wrap' }, r.name, ' ', h('span', { class: 'faint mono', text: r.area })), h('td', { class: 'n', text: fmtValue(r.value) }), h('td', { class: 'num', text: r.period }), h('td', { class: 'num', text: fmtAt(r.available_at) }), h('td', {}, pitBadge(r.pit)),
            h('td', { class: 'file', text: r.series_id })))))),
        h('section', { class: 'mm-chart', 'aria-label': 'Ranking' }, h('h3', { text: 'Ranked by value' }), h('p', { text: rows.length > 30 ? 'The 30 highest values. Bar colour shows how the date was set.' : 'Bar colour shows how the date was set.' }), rankBars(p.rows, unit))));
  }

  // ---- assemble
  function fillPanelControls() {
    const list = (env.concepts && env.concepts.concepts) || [];
    conSel.replaceChildren(...(list.length ? list.map((c) => h('option', { value: c.id, text: c.title })) : [h('option', { value: '', text: 'No concepts available' })]));
    if (!list.some((c) => c.id === st.concept)) st.concept = list.length ? list[0].id : '';
    conSel.value = st.concept;
    conSel.disabled = !list.length;
    regSel.replaceChildren(...env.presets.map((p) => h('option', { value: p.id, text: `${p.label} (${p.members})` })), h('option', { value: 'custom', text: 'Custom list\u2026' }));
    regSel.value = st.preset;
    customIn.value = st.custom;
    pAsOf.value = st.pAsOf;
    pStrict.checked = st.pStrict;
    syncControls();
  }
  async function loadStored() {
    const r = await apiJson('/api/world/series');
    env.stored = r.series;
    fillSeriesSelect();
  }
  provSel.addEventListener('change', () => { renderProvider(); });
  queryIn.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); search(); } });
  searchBtn.addEventListener('click', search);
  serSel.addEventListener('change', () => { st.sid = serSel.value; loadView(); });
  serAsOf.addEventListener('change', () => { st.asOf = serAsOf.value; loadView(); });
  serStrict.addEventListener('change', () => { st.strict = serStrict.checked; loadView(); });
  conSel.addEventListener('change', () => { st.concept = conSel.value; loadPanel(); });
  regSel.addEventListener('change', () => { st.preset = regSel.value; syncControls(); if (st.preset !== 'custom') loadPanel(); else customIn.focus(); });
  customIn.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); st.custom = customIn.value; loadPanel(); } });
  customIn.addEventListener('change', () => { st.custom = customIn.value; });
  pAsOf.addEventListener('change', () => { st.pAsOf = pAsOf.value; loadPanel(); });
  pStrict.addEventListener('change', () => { st.pStrict = pStrict.checked; loadPanel(); });
  showBtn.addEventListener('click', () => { st.custom = customIn.value; loadPanel(); });
  syncBtn.addEventListener('click', () => {
    st.custom = customIn.value;
    const body = { concept: st.concept, areas: areasOf().split(',').filter(Boolean) };
    if (st.pAsOf) body.as_of = st.pAsOf;
    startJob('/api/world/sync', body);
  });
  serAsOf.value = st.asOf;
  serStrict.checked = st.strict;
  renderModes();

  const storeLabel = h('span', { class: 'aside mono', title: '' });
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: 'World data' }), h('p', { class: 'lede', text: 'Macro series from official sources, kept point in time: every value remembers when it became known.' }), storeLabel),
    jobBox,
    h('h2', { class: 'section-title', text: 'Find a series' }),
    h('div', { class: 'wd-bar' }, control('wd-provider', 'Provider', provSel), control('wd-query', 'Search', queryIn), searchBtn),
    provInfo, resultsBox,
    h('h2', { class: 'section-title', text: 'Series' }),
    asOfNote,
    h('div', { class: 'wd-bar' }, h('div', { class: 'field wide-field' }, h('label', { class: 'lab', for: 'wd-series', text: 'Stored series' }), serSel),
      control('wd-asof', 'As of (00:00 UTC)', serAsOf),
      h('label', { class: 'field check' }, serStrict, h('span', { class: 'lab', text: 'Ignore estimated dates' })),
      h('div', { class: 'field seg-field' }, h('span', { class: 'lab', text: 'Lines' }), modeSeg), exportLink),
    serBox,
    h('h2', { class: 'section-title', text: 'Regions' }),
    asOfNote.cloneNode(true),
    h('div', { class: 'wd-bar' }, control('wd-concept', 'Concept', conSel), control('wd-region', 'Region', regSel), customField,
      control('wd-pasof', 'As of (00:00 UTC)', pAsOf),
      h('label', { class: 'field check' }, pStrict, h('span', { class: 'lab', text: 'Ignore estimated dates' })), showBtn, syncBtn, panelExport),
    panelBox,
    h('p', { class: 'fine', text: 'Values come from the providers\u2019 own services under their terms. Nothing is bundled with VietQuant. Dates marked Estimated use a typical publication lag and are approximate; use \u201cIgnore estimated dates\u201d for a strict test.' })));
  resultsBox.replaceChildren(h('p', { class: 'faint', text: 'Reading providers\u2026' }));
  serBox.replaceChildren(h('p', { class: 'faint', text: 'Reading the store\u2026' }));
  panelBox.replaceChildren(h('p', { class: 'faint', text: 'Reading concepts\u2026' }));
  renderJob();

  (async () => {
    try {
      const [provs, status, concepts, regs] = await Promise.all([apiJson('/api/world/providers'), apiJson('/api/world/status'), apiJson('/api/world/concepts'), apiJson('/api/world/regions')]);
      if (!alive) return;
      env.providers = provs.providers; env.status = status; env.concepts = concepts; env.presets = regs.presets;
      storeLabel.textContent = 'Store: \u2026/' + status.store.split(/[\\/]/).slice(-2).join('/'); storeLabel.title = 'Macro store: ' + status.store;
      await loadStored();
      if (!alive) return;
    } catch (err) {
      if (!alive) return;
      resultsBox.replaceChildren(errorBlock('World data could not be read', err.message));
      serBox.replaceChildren(); panelBox.replaceChildren();
      return;
    }
    const keyless = env.providers.find((p) => p.name === 'worldbank') || env.providers.find((p) => !p.requires_key) || env.providers[0];
    provSel.replaceChildren(...env.providers.map((p) => h('option', { value: p.name, text: p.title + (p.requires_key ? (p.key_present ? ' (key set)' : ' (key needed)') : '') })));
    if (!env.providers.length) provSel.append(h('option', { value: '', text: 'No providers installed' }));
    provSel.value = env.providers.some((p) => p.name === st.provider) ? st.provider : (keyless ? keyless.name : '');
    searchBtn.disabled = !env.providers.length;
    queryIn.value = st.query;
    renderProvider();
    renderResults();
    fillPanelControls();
    await Promise.all([loadView(), loadPanel()]);
    if (st.job && st.job.status === 'running') poll();
  })();
  return {
    run: () => queryIn.focus(),
    destroy() { alive = false; clearTimeout(timer); chart && chart.destroy(); },
  };
}

// ---------------------------------------------------------------- router
const PAGES = [
  { id: 'home', title: 'Runs', mount: homePage },
  { id: 'backtest', title: 'Backtest', mount: backtestPage },
  { id: 'optimize', title: 'Optimize', mount: optimizePage },
  { id: 'factor', title: 'Factor lab', mount: factorPage },
  { id: 'portfolio', title: 'Portfolio', mount: portfolioPage },
  { id: 'regime', title: 'Regimes', mount: regimePage },
  { id: 'rl', title: 'Reinforcement learning', mount: rlPage },
  { id: 'book', title: 'Order book', mount: bookPage },
  { id: 'hft', title: 'Tick-level', mount: hftPage },
  { id: 'live', title: 'Live stream', mount: livePage },
  { id: 'mm', title: 'Market making', mount: mmPage },
  { id: 'data', title: 'Data', mount: dataPage },
  { id: 'world', title: 'World data', mount: worldPage },
];
const NAV = [[null, ['home']], ['Research', ['backtest', 'optimize', 'factor', 'portfolio', 'regime', 'rl']], ['Market microstructure', ['book', 'hft', 'live', 'mm']], ['Workspace', ['data', 'world']]];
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
    { group: 'Run', label: 'Optimize the demo strategy', run: () => go('optimize', { config: optimizeFrom(DEFAULT_BACKTEST()), run: true }) },
    { group: 'Run', label: 'Evaluate the demo factor', run: () => go('factor', { config: DEFAULT_FACTOR(), run: true }) },
    { group: 'Run', label: 'Allocate the demo portfolio', run: () => go('portfolio', { config: DEFAULT_PORTFOLIO(), run: true }) },
    { group: 'Run', label: 'Run the tick-level demo', run: () => go('hft', { config: DEFAULT_HFT(), run: true }) },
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
