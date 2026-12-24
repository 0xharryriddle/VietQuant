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

// ---------------------------------------------------------------- language (before first paint)
const LANG_KEY = 'vq.lang.v1';
const LANGS = ['vi', 'en'];
const CATALOG = window.VQ_I18N || {};
function langPref() {
  try { const v = localStorage.getItem(LANG_KEY); if (LANGS.includes(v)) return v; } catch { /* storage disabled: follow the browser */ }
  return String(navigator.language || 'en').toLowerCase().startsWith('vi') ? 'vi' : 'en';
}
let LANG = langPref();
const LOCALE = () => (LANG === 'vi' ? 'vi-VN' : 'en-US');
document.documentElement.lang = LANG;
/** Text for `id` in the current language, with `{name}` placeholders filled from `vars`; unknown ids show the id itself. */
function t(id, vars) {
  let s = (CATALOG[LANG] || {})[id];
  if (s === undefined) s = (CATALOG.en || {})[id];
  if (s === undefined) s = id;
  return vars ? s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m)) : s;
}
const hasMsg = (id) => Object.prototype.hasOwnProperty.call(CATALOG[LANG] || {}, id);
/** `t` in another language, for text that belongs to a document (a Research Card) rather than to the screen. */
function tl(lang, id, vars) {
  const saved = LANG;
  LANG = lang;
  try { return t(id, vars); } finally { LANG = saved; }
}
/** Server-supplied names and summaries by id (`sampler_tpe`); anything not in the catalog keeps the server's own text. */
const tk = (prefix, key, fallback) => (hasMsg(`${prefix}_${key}`) ? t(`${prefix}_${key}`) : fallback);
/** A message whose `{name}` slots hold DOM nodes (links, code): returns text and nodes in order. */
function rich(id, nodes) {
  return t(id).split(/(\{\w+\})/).map((part) => { const m = /^\{(\w+)\}$/.exec(part); return m && nodes[m[1]] ? nodes[m[1]] : part; });
}
/**
 * Tables of labels are built again when the language changes: `lazy` keeps a module-level table
 * readable as a plain object or array while its text follows the current language.
 */
function lazy(make) {
  let lang = null, cur = null;
  const get = () => { if (lang !== LANG) { cur = make(); lang = LANG; } return cur; };
  return new Proxy(Array.isArray(get()) ? [] : {}, {
    get: (_, k) => Reflect.get(get(), k),
    has: (_, k) => k in get(),
    ownKeys: () => Reflect.ownKeys(get()),
    getOwnPropertyDescriptor: (_, k) => { const d = Reflect.getOwnPropertyDescriptor(get(), k); if (d && k !== 'length') d.configurable = true; return d; },
  });
}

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
/** Replace a node's children, skipping null and false as `h` does (native replaceChildren writes them as text). */
const put = (node, ...kids) => node.replaceChildren(...kids.flat().filter((k) => k != null && k !== false));
/** A table box scrolls when its table needs more room than the screen gives. While it scrolls it is a
 * named group in the tab order, so the arrow keys can scroll it (WCAG 2.1.1); when all fits it is not a stop.
 * A group, not a region: several on one page would be landmarks with the same name. */
const shownBoxes = new WeakSet();
const SCROLL_WATCH = new ResizeObserver((entries) => {
  for (const { target: box } of entries) {
    if (!box.isConnected) { if (shownBoxes.has(box)) SCROLL_WATCH.unobserve(box); continue; }
    shownBoxes.add(box);
    if (box.scrollWidth > box.clientWidth + 1 || box.scrollHeight > box.clientHeight + 1) {
      box.tabIndex = 0; box.setAttribute('role', 'group'); box.setAttribute('aria-label', t('scrollable_table'));
    } else { box.removeAttribute('tabindex'); box.removeAttribute('role'); box.removeAttribute('aria-label'); }
  }
});
function scrollBox(attrs, ...kids) {
  const box = h('div', attrs, ...kids);
  SCROLL_WATCH.observe(box);
  return box;
}
/** The header of a column of row buttons: no visible text, a name for screen readers. */
const actsHead = () => h('th', { class: 'acts' }, h('span', { class: 'sr-only', text: t('actions') }));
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
const nf = (d) => { const k = LANG + d; if (!NF.has(k)) NF.set(k, new Intl.NumberFormat(LOCALE(), { minimumFractionDigits: d, maximumFractionDigits: d })); return NF.get(k); };
const fmtNum = (v, d = 0) => (v == null || !Number.isFinite(Number(v)) ? t('n_a') : (Number(v) < 0 ? MINUS : '') + nf(d).format(Math.abs(Number(v))));
const fmtInt = (v) => fmtNum(v, 0);
const fmtPct = (v, d = 2) => (v == null || !Number.isFinite(v) ? t('n_a') : fmtNum(v * 100, d) + '%');
/** A decimal written with a point (`0.05`) as the current locale writes it (`0,05` in Vietnamese). */
const localDec = (s) => (LANG === 'vi' ? String(s).replace('.', ',') : String(s));
/** What a person typed in a number field, with the Vietnamese decimal comma read as a point. */
const numRaw = (s) => (LANG === 'vi' && /^[-+]?\d+,\d*$|^[-+]?,\d+$/.test(s) ? s.replace(',', '.') : s);
const fmtVal = (v) => (typeof v === 'number' ? (Number.isInteger(v) ? fmtInt(v) : localDec(String(v)).replace('-', MINUS)) : Array.isArray(v) ? v.join(', ') : String(v));
function fmtMetric(m) {
  const v = m && m.value;
  if (v == null || !Number.isFinite(v)) return t('n_a');
  switch (m.format) {
    case 'pct': return fmtPct(v);
    case 'int': case 'periods': return fmtInt(v);
    case 'ratio': return fmtNum(v, 2);
    case 'bps': return fmtNum(v, 2) + '\u00a0bp';
    case 'money': return fmtNum(v, 2);
    default: return Math.abs(v) >= 1e4 ? fmtNum(v, 0) : fmtNum(v, Math.abs(v) < 1 ? 3 : 2);
  }
}
const fmtBytes = (n) => (n < 1024 ? fmtInt(n) + '\u00a0B' : n < 1048576 ? fmtNum(n / 1024, 1) + '\u00a0KB' : fmtNum(n / 1048576, 1) + '\u00a0MB');
const fmtSecs = (ms) => (ms < 10000 ? fmtNum(ms / 1000, 1) : fmtInt(ms / 1000)) + '\u00a0s';
const fmtClock = (ts) => new Intl.DateTimeFormat(LOCALE(), { hour: '2-digit', minute: '2-digit' }).format(ts);
function ago(ts) {
  const s = Math.max(0, (Date.now() - ts) / 1000);
  if (s < 60) return t('just_now');
  if (s < 3600) return t('min_ago', { v0: fmtInt(Math.floor(s / 60)) });
  if (s < 86400) return t('h_ago', { v0: fmtInt(Math.floor(s / 3600)) });
  return new Intl.DateTimeFormat(LOCALE(), { day: 'numeric', month: 'short', year: 'numeric' }).format(ts);
}
/** "3 symbols": `noun` is a catalog id holding "one|many" (Vietnamese has one form). */
const plural = (n, noun) => { const forms = t(noun).split('|'); return `${fmtInt(n)} ${n === 1 || forms.length < 2 ? forms[0] : forms[1]}`; };
/** A server identifier as a label: the catalog's `term_<id>` when there is one, otherwise the id with spaces. */
const humanize = (key) => tk('term', String(key), String(key).replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase()));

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
    if (!ok) throw new Error(t('copying_is_not_available_in_this_browser'));
  }
}

// ---------------------------------------------------------------- vocabulary (labels in the user's words)
const STRATEGY_NAMES = lazy(() => ({
  sma_crossover: t('sma_crossover'), xs_momentum: t('cross_sectional_momentum'), zscore_reversion: t('z_score_mean_reversion'),
  inverse_volatility: t('inverse_volatility'), buy_and_hold: t('buy_and_hold'), optimized_portfolio: t('optimised_portfolio'), ml_signal: t('ml_signal'),
  pipeline: t('algo_pipeline'), carry: t('carry'), macro_filter: t('macro_filter'), risk_parity_vol_target: t('risk_parity_at_a_volatility_target'), trend_following: t('trend_following'), tsmom: t('time_series_momentum'), xs_momentum_ls: t('long_short_momentum'), executor_controller: t('executor_controller'), framework: t('alpha_framework'), nested: t('nested_execution'),
}));
const stratLabel = (n) => STRATEGY_NAMES[n] || (n ? humanize(n) : t('strategy'));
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
const JSON_HINTS = lazy(() => ({
  schedule: t('when_to_rebalance_such_as_every_21'),
  select: t('which_names_to_hold_such_as_top'),
  weigh: t('equal_inverse_volatility_risk_parity_hrp_min'),
  limits: t('weight_limits_such_as_cap_0_6'),
  calendar: t('a_market_id_such_as_vn_hose'),
  executor: t('the_executor_to_start_as_json_position'),
  rules: t('optional_rules_for_the_executors_as_json'),
  alpha: t('the_signal_model_a_name_such_as'),
  portfolio: t('how_insights_become_weights_equal_insight'),
  risk: t('one_risk_rule_or_a_list_such'),
  execution: t('how_orders_are_sent_immediate_vwap_pov'),
  algo_options: t('optional_limits_for_the_execution_algorithm'),
  outer: t('the_daily_strategy_that_decides_as_name'),
  algo: t('how_each_day_s_orders_are_worked'),
}));
const STRAT_DESC = lazy(() => ({
  framework: t('an_alpha_model_emits_insights_portfolio'),
  nested: t('an_outer_daily_strategy_decides_its_orders'),
}));
/** Labels for the composed strategies' settings, which would otherwise borrow another strategy's wording. */
const STRAT_LABELS = lazy(() => ({
  alpha: t('alpha_model'), portfolio: t('portfolio_construction'), risk: t('risk_rules'), execution: t('execution_model'), algo_options: t('algorithm_options'),
  alpha_every: t('run_alpha_every'), rebalance_every: t('rebalance_every'), flat_tolerance: t('flat_tolerance'), min_change: t('smallest_weight_change'),
  outer: t('outer_strategy'), algo: t('execution_algorithm'), timeframe: t('outer_bar'), tz: t('time_zone'), carry: t('carry_unfinished_orders_to_the_next_day'),
  max_child_qty: t('largest_child_order'), min_quantity: t('smallest_child_order'), band: t('price_band'),
}));
const STRAT_UNITS = lazy(() => ({ alpha_every: t('bars'), rebalance_every: t('bars'), max_child_qty: t('shares'), min_quantity: t('shares') }));
const STRAT_HELP = lazy(() => ({
  alpha_every: t('how_often_the_alpha_model_produces_insights'), rebalance_every: t('how_often_the_targets_are_rebuilt_and'),
  flat_tolerance: t('a_flat_insight_counts_as_a_hit'), min_change: t('orders_go_out_only_when_a_target'),
  timeframe: t('the_decision_bar_of_the_outer_strategy'), tz: t('the_zone_whose_calendar_date_is_the'),
  max_child_qty: t('optional_caps_each_child_order_empty_means'), min_quantity: t('child_orders_below_this_size_are_skipped'), band: t('optional_keeps_child_orders_within_this'),
}));
/** key -> [label, unit, help] */
const PARAMS = lazy(() => ({
  fast: [t('fast_window'), t('bars')], slow: [t('slow_window'), t('bars')], window: [t('window'), t('bars')], lookback: [t('lookback'), t('bars')],
  skip: [t('skip'), t('bars'), t('most_recent_bars_left_out_of_the')], horizon: [t('horizon'), t('bars')], rebalance_every: [t('rebalance_every'), t('bars')],
  top: [t('long_the_top'), t('symbols')], bottom: [t('short_the_bottom'), t('symbols')], gross: [t('gross_exposure'), t('equity')],
  entry: [t('entry_z_score')], exit: [t('exit_z_score')], long_only: [t('long_only')], symbols: [t('symbols_2'), null, t('comma_separated_empty_means_all_symbols')],
  weights: [t('weights'), null, t('comma_separated_in_symbol_order_empty_means')], threshold: [t('threshold')], mode: [t('mode')],
  predictions: [t('predictions')], predictions_file: [t('predictions_file')], optimizer: [t('optimiser')], covariance: [t('covariance_estimator')],
  max_weight: [t('max_weight')], max_gross: [t('max_gross')], risk_aversion: [t('risk_aversion')], ewma_lambda: [t('ewma_decay')], turnover_penalty: [t('turnover_penalty')],
  gamma: [t('risk_aversion_2')], horizon_s: [t('horizon'), 's'], order_size: [t('order_size')], max_inventory: [t('max_inventory')], refresh_s: [t('quote_refresh'), 's'],
  bps: [t('slippage'), 'bps'], coefficient: [t('impact_coefficient')], initial_price: [t('initial_price')], levels: [t('book_levels')],
  limit_rate: [t('limit_order_rate'), '/\u00a0s'], limit_decay: [t('limit_rate_decay')], market_rate: [t('market_order_rate'), '/\u00a0s'],
  hawkes_excitation: [t('hawkes_excitation')], hawkes_decay: [t('hawkes_decay')], cancel_rate: [t('cancel_rate')], mean_order_size: [t('mean_order_size')],
  fair_value_vol: [t('fair_value_volatility')], fair_value_reversion: [t('fair_value_reversion')], fair_value_bias: [t('fair_value_bias')],
  spread: [t('spread'), t('price_units')], spread_bps: [t('spread'), 'bps'], volume_limit: [t('volume_limit'), t('bar_volume')], price_impact: [t('price_impact')],
  gamma: [t('permanent_impact')], eta: [t('temporary_impact')], alpha: [t('permanent_exponent')], beta: [t('temporary_exponent')], delta: [t('turnover_exponent')],
  impact_time: [t('impact_time'), t('bars')], permanent_fraction: [t('permanent_impact_paid'), '\u00d7'], noise_bps: [t('noise'), 'bps'], shares_out: [t('shares_outstanding')],
  sigma: [t('volatility_per_bar')], seed: [t('seed')], kappa: [t('impact')], resilience: [t('resilience')], every: [t('every'), t('bars')], executor: [t('executor')], rules: [t('rules')],
  schedule: [t('schedule')], select: [t('selection')], weigh: [t('weighting')], limits: [t('limits')], calendar: [t('calendar')],
}));
const paramLabel = (k) => (PARAMS[k] ? PARAMS[k][0] : humanize(k));
const paramUnit = (k) => (PARAMS[k] ? PARAMS[k][1] : null);
const paramHelp = (k) => (PARAMS[k] ? PARAMS[k][2] : null);
const SLIPPAGE_NAMES = lazy(() => ({
  none: t('none'), fixed_bps: t('fixed'), sqrt_impact: t('square_root_impact'), fixed_spread: t('fixed_spread'), volume_share: t('volume_share'),
  almgren_chriss: t('almgren_chriss_impact'), transient: t('transient_impact'),
}));
const SLIPPAGE_HELP = lazy(() => ({
  none: t('orders_fill_at_the_reference_price'),
  fixed_bps: t('every_market_type_fill_pays_the_same'),
  sqrt_impact: t('cost_grows_with_the_square_root_of'),
  fixed_spread: t('pays_half_of_a_fixed_spread_price'),
  volume_share: t('price_moves_with_the_square_of_the'),
  almgren_chriss: t('temporary_plus_permanent_impact_from_the'),
  transient: t('impact_that_builds_with_each_fill_and'),
}));
const FILL_NAMES = lazy(() => ({ touch: t('touch'), through: t('trade_through'), prob: t('probability'), queue: t('queue_position') }));
const FILL_HELP = lazy(() => ({
  touch: t('a_limit_order_fills_when_the_price'),
  through: t('a_limit_order_fills_only_when_the'),
  prob: t('a_touch_fills_with_the_chance_below'),
  queue: t('a_limit_order_waits_behind_the_volume'),
}));
const PART_NAMES = lazy(() => ({ market: t('market_orders'), limit: t('limit_orders'), at_open: t('opening_auction_ato'), at_close: t('closing_auction_atc'), mtl: t('market_to_limit_orders') }));
const INTRABAR_NAMES = lazy(() => ({
  pessimistic: t('worst_case_first_default'), ohlc: t('open_high_low_close'), olhc: t('open_low_high_close'), nearest: t('nearest_extreme_to_the_open_first'),
}));
const INTRABAR_TEXT = lazy(() => ({
  pessimistic: t('the_stop_is_assumed_to_fill_first'),
  ohlc: t('the_bar_is_walked_open_high_low'),
  olhc: t('the_bar_is_walked_open_low_high'),
  nearest: t('the_extreme_nearer_to_the_open_is'),
}));
const BASELINE_NAMES = lazy(() => ({
  buy_and_hold: t('buy_and_hold_2'), sma_trend: t('sma_trend'), twap: t('twap'), equal_weight: t('equal_weight'), aggressive: 'aggressive', passive: 'passive', random: 'random', immediate: 'immediate', momentum: 'momentum', merton: t('merton'), inverse_volatility: t('inverse_volatility_2'),
  avellaneda_stoikov: t('avellaneda_stoikov'), inventory_skew: t('inventory_skew'), fixed_spread: t('fixed_spread_2'), lsm: t('least_squares_monte_carlo'),
}));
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
  const el = h('div', { class: 'toast ' + kind, role: kind === 'error' ? 'alert' : 'status' },
    icon(kind === 'error' ? 'alert' : 'info'), h('span', { text: message }),
    h('button', { type: 'button', 'aria-label': t('dismiss'), onclick: () => el.remove() }, '\u00d7'));
  box.append(el);
  while (box.children.length > 3) box.firstChild.remove();
  setTimeout(() => el.remove(), kind === 'error' ? 10000 : 4000);
}

// ---------------------------------------------------------------- API
class ApiError extends Error {
  constructor(message, status, code, details) { super(message); this.status = status; this.code = code; this.details = details; }
}
/** The server's message, in the user's language when the error code says everything there is to say. */
const errorText = (code, message) => (hasMsg('error_' + code) ? t('error_' + code) : message);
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
    throw new ApiError(t('the_vietquant_server_is_not_responding_check'), 0, 'network');
  }
  if (!res.ok) {
    let message = t('the_server_answered', { status: res.status }), code = 'http', details;
    try { const j = await res.json(); message = errorText(j.error.code, j.error.message); code = j.error.code; details = j.error.details; } catch { /* non-JSON error */ }
    throw new ApiError(message, res.status, code, details);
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
  const labelNode = (label, optional) => h('span', { class: 'lab' }, label, optional ? h('span', { class: 'opt', text: t('optional') }) : null);
  const wrap = (label, ctl, { hint, wide, optional, err } = {}) => {
    const id = 'f' + Math.random().toString(36).slice(2, 9);
    const control = ctl.matches && ctl.matches('input,select,textarea') ? ctl : ctl.querySelector('input,select,textarea');
    if (control) control.id = id;
    const hintNode = hint ? h('span', { class: 'hint', id: id + '-h', text: hint }) : null;
    if (err) err.id = id + '-e';
    const described = [err && err.id, hintNode && hintNode.id].filter(Boolean).join(' ');
    if (control && described) control.setAttribute('aria-describedby', described);
    return h('div', { class: 'field' + (wide ? ' wide' : '') }, h('label', { for: id }, labelNode(label, optional)), ctl, err, hintNode);
  };
  function numCheck(raw, { kind, min, max, optional }) {
    if (raw === '') return optional ? null : t('enter_a_value');
    const v = Number(raw);
    if (!Number.isFinite(v) || !/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(raw)) return t('enter_a_number_such_as', { v0: fmtNum(0.5, 1) });
    if (kind === 'int' && !Number.isInteger(v)) return t('enter_a_whole_number', { v0: min != null && max != null ? t('from_to', { v0: fmtInt(min), v1: fmtInt(max) }) : '' });
    if (min != null && max != null && (v < min || v > max)) return t('enter_a_from_to', { v0: kind === 'int' ? t('whole_number') : 'number', v1: fmtVal(min), v2: fmtVal(max) });
    if (min != null && v < min) return t('enter_or_more', { v0: fmtVal(min) });
    if (max != null && v > max) return t('enter_or_less', { v0: fmtVal(max) });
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
      const show = (s) => (numeric ? localDec(s) : s);
      const inp = h('input', {
        type: kind === 'date' ? 'date' : 'text', class: numeric ? 'num-in' : null,
        inputmode: kind === 'int' ? 'numeric' : numeric ? 'decimal' : null, autocomplete: 'off', spellcheck: 'false',
        placeholder: placeholder != null ? placeholder : def != null ? show(String(def)) : null,
        value: cur == null ? '' : show(String(dec ? dec(cur) : cur)),
      });
      const read = () => (numeric ? numRaw(inp.value.trim()) : inp.value.trim());
      const err = errorBox();
      const write = () => {
        const raw = read();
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
        const raw = read();
        const base = numeric ? numCheck(raw, { kind, min, max, optional }) : (!optional && raw === '' && kind !== 'date' ? t('enter_a_value') : null);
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
      const help = hint || (optional && def != null && cur == null ? t('default', { v0: fmtVal(def) }) : null);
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
        if (raw === '') return optional ? null : t('enter_a_value');
        if (json) { try { parse(raw); } catch { return t('enter_valid_json_such_as_every_21'); } }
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
        root.replaceChildren(h('div', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), t('the_dashboard_could_not_be_drawn')), h('p', { text: err.message })));
      }
    },
    retheme() { if (payload) { const p = payload, [pre, post] = lead; this.show(p, pre, post); } },
  };
}

/**
 * A run button while its run works: it stays focusable (a disabled button would drop focus to the page) and
 * says it is busy; the run functions ignore a second press while one is in flight.
 */
function busyButton(btn, on) {
  if (on) { btn.setAttribute('aria-busy', 'true'); btn.setAttribute('aria-disabled', 'true'); }
  else { btn.removeAttribute('aria-busy'); btn.removeAttribute('aria-disabled'); }
}
/** Reveal results below settings on mobile. After navigation the demo launcher no longer exists. */
function showResults(section) {
  const stacked = window.matchMedia('(max-width: 1100px)').matches;
  if (stacked) section.scrollIntoView({ block: 'start' });
  if (stacked || document.activeElement === document.body) section.focus({ preventScroll: true });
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
  const jsonArea = h('textarea', { rows: 28, spellcheck: 'false', 'aria-label': t('configuration_as_json'), 'aria-describedby': 'cfg-json-e' });
  const jsonErr = h('div', { class: 'json-err', id: 'cfg-json-e', role: 'status' });
  const jsonBox = h('div', { class: 'json-wrap', hidden: true }, jsonArea, jsonErr,
    h('p', { class: 'hint faint', text: t('the_server_checks_the_configuration_when_you') }));
  const runBtn = h('button', { class: 'btn btn-primary', type: 'button' }, spec.action, h('kbd', { text: MOD + '\u00a0\u21b5' }));
  const modeBtn = h('button', { class: 'btn btn-quiet btn-small', type: 'button' }, t('edit_as_json'));
  const undoBtn = h('button', { class: 'btn btn-quiet btn-small', type: 'button', hidden: true }, t('undo'));
  const resetBtn = h('button', { class: 'btn btn-quiet', type: 'button' }, t('reset'));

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
      if (v === null || typeof v !== 'object' || Array.isArray(v)) throw new Error(t('the_configuration_must_be_a_json_object'));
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
    modeBtn.textContent = mode === 'json' ? t('edit_as_form') : t('edit_as_json');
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
  const presetSel = h('select', {}, h('option', { value: '' }, t('choose_a_preset')), Object.keys(presets).map((k) => h('option', { value: k }, k)));
  presetSel.onchange = () => { if (presetSel.value) { replaceConfig(presets[presetSel.value]); presetSel.value = ''; } };
  const presetId = 'preset-' + spec.key;
  presetSel.id = presetId;

  function renderPlan() {
    const d = spec.describe(st.cfg);
    stage.put(h('section', { class: 'plan', 'aria-label': t('run_plan') },
      h('h2', { text: d.title }),
      d.items.length ? h('ul', {}, d.items.map((t) => h('li', { text: t }))) : null,
      h('p', { class: 'how' }, t('with', { action: spec.action }), h('kbd', { text: MOD + '\u00a0\u21b5' }), t('or_the_button_below_the_settings', { v0: d.after || '' }))));
  }
  function renderBar() {
    const kids = [];
    if (st.state === 'running') {
      const secs = h('span', { class: 'num', text: '0.0\u00a0s' });
      const t0 = st.started;
      clearInterval(timer);
      timer = setInterval(() => { secs.textContent = fmtSecs(performance.now() - t0); }, 100);
      kids.push(h('span', { class: 'run-state', role: 'status' }, h('span', { class: 'spin' }), `${spec.busy}\u2026`, secs),
        h('button', { class: 'btn btn-small', type: 'button', onclick: cancel }, t('cancel')));
    } else {
      clearInterval(timer);
      if (st.state === 'invalid') kids.push(h('span', { class: 'run-state fail', role: 'status' }, icon('alert'), t('fix_the_highlighted_setting_to_run')));
      else if (st.state === 'cancelled') kids.push(h('span', { class: 'run-state', role: 'status' }, icon('stop'), st.result ? t('cancelled_the_previous_result_is_still_shown') : t('cancelled')));
      else if (st.state === 'failed') kids.push(h('span', { class: 'run-state fail', role: 'status' }, icon('alert'), t('the_did_not_run', { noun: spec.noun })));
      if (st.result && st.state !== 'failed') {
        if (stale()) kids.push(h('span', { class: 'run-state stale' }, icon('stale'), t('settings_changed_since_this_run'), h('button', { class: 'linkish', type: 'button', onclick: runNow }, t('run_again'))));
        else if (st.state === 'done' && st.took) kids.push(h('span', { class: 'run-state ok' }, icon('check'), t('finished_in_at', { v0: fmtSecs(st.took), v1: fmtClock(st.at) })));
        else if (st.state === 'done') kids.push(h('span', { class: 'run-state ok' }, icon('check'), t('reopened_from_your_recent_runs')));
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
        const b = e.currentTarget;
        if (b.getAttribute('aria-busy')) return;
        busyButton(b, true);
        // the report is written in the page language, like the dashboard on screen
        const path = `${typeof ex.path === 'function' ? ex.path(st.runConfig) : ex.path}?lang=${LANG}`;
        try { const res = await api(path, { method: 'POST', body: bodyOf(st.runConfig) }); download(await res.blob(), `vietquant-${spec.key}${ex.suffix}.html`); }
        catch (err) { toast(t('failed', { label: ex.label, message: err.message })); }
        finally { busyButton(b, false); }
      } }, ex.label));
    }
    if (st.result.payload) acts.push(h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => download(new Blob([JSON.stringify(st.result.payload)], { type: 'application/json' }), `vietquant-${spec.key}-payload.json`) }, t('download_data')));
    if (spec.actions) acts.push(...spec.actions(st.result, st.runConfig));
    const copy = h('button', { class: 'btn btn-quiet btn-small', type: 'button' }, t('copy_configuration'));
    copy.onclick = async () => {
      try { await copyText(JSON.stringify(bodyOf(st.runConfig), null, 2)); copy.replaceChildren(icon('check'), t('copied')); setTimeout(() => copy.replaceChildren(t('copy_configuration')), 1600); }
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
      h('h2', {}, icon('alert'), t('the_did_not_run_2', { noun: spec.noun })),
      h('p', { text: err.message }),
      h('p', { class: 'muted', text: t('your_settings_are_unchanged_adjust_them_and') }),
      h('div', { class: 'actions' }, h('button', { class: 'btn', type: 'button', onclick: runNow }, t('try_again')),
        st.result ? h('button', { class: 'btn btn-quiet', type: 'button', onclick: () => { st.state = 'done'; showResult(); renderBar(); } }, t('show_the_previous_result')) : null)));
  }
  function cancel() { if (ctl) { ctl.abort(); } }
  function setRunning(on) {
    busyButton(runBtn, on);
    if (on) runBtn.replaceChildren(h('span', { class: 'spin' }), spec.action);
    else runBtn.replaceChildren(spec.action, h('kbd', { text: MOD + '\u00a0\u21b5' }));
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
    showResults(resultsBox);
    announce(spec.busy + '\u2026');
    try {
      const result = await apiJson(spec.path, { method: 'POST', body: bodyOf(config), signal: mine.signal });
      st.result = result; st.runConfig = clone(config); st.state = 'done';
      st.took = performance.now() - st.started; st.at = Date.now();
      stage.busy(false);
      showResult();
      addHistory(spec.key, config, result, spec.headline(result));
      announce(t('finished', { v0: humanize(spec.noun) }));
    } catch (err) {
      stage.busy(false);
      if (err.name === 'AbortError') {
        st.state = 'cancelled';
        if (st.result) showResult(); else renderPlan();
        announce(t('cancelled'));
      } else {
        st.state = 'failed'; st.error = err;
        showError(err);
        announce(t('error', { message: err.message }));
      }
    } finally {
      ctl = null;
      setRunning(false);
      renderBar();
    }
  }
  runBtn.onclick = runNow;

  const config = h('section', { class: 'config', 'aria-label': t('settings') }, h('h2', { class: 'sr-only', text: t('settings') }),
    h('div', { class: 'config-head' },
      h('div', { class: 'field' }, h('label', { class: 'lab', for: presetId, text: t('start_from') }), presetSel), modeBtn),
    h('div', { class: 'config-body' }, formBox, jsonBox),
    h('div', { class: 'config-foot' }, runBtn, undoBtn, resetBtn));
  const resultsBox = h('section', { class: 'results', 'aria-label': t('results'), tabindex: '-1' }, h('h2', { class: 'sr-only', text: t('results') }), bar, stage.root);
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: spec.title }), spec.lede ? h('p', { class: 'lede', text: spec.lede }) : null),
    h('div', { class: 'workbench' }, config, resultsBox)));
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
/** What the backend uses when a backtest config leaves `account.initial_cash` out (`/api/catalog` defaults). */
const backendCash = () => S.catalog.defaults.account.initial_cash;
/** A bundled backtest demo as the server sends it, with its title in the page language. */
function backtestDemo(key) {
  const d = clone(S.catalog.demos.backtests[key]);
  d.title = tk('demo_title', key, d.title);
  return d;
}
const DEFAULT_BACKTEST = () => ({
  title: t('sma_crossover_backtest'),
  data: { synthetic: { symbols: ['IDX', 'TECH', 'BANK', 'ENERGY'], periods: 1260, seed: 11 } },
  strategy: { name: 'sma_crossover', params: { fast: 20, slow: 100 } },
  account: { initial_cash: backendCash() },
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
    bench.replaceChildren(F.select(t('benchmark'), 'benchmark', [['', t('none')], ...syms.map((s) => [s, s])], { wide: true, hint: t('one_of_the_data_symbols_its_buy') }));
  };
  const pl = cat.plugins || { data_sources: [], cost_models: [], slippage_models: [], market_makers: [] };
  const sources = [
    [t('synthetic'), !isCsv && !isPlugin, () => { if (isCsv || isPlugin) { c.data = { synthetic: { symbols: ['AAA', 'BBB', 'CCC', 'DDD'], periods: 1260, seed: 7 } }; delete c.benchmark; rerender(); } }],
    [t('workspace_csv'), isCsv, () => { if (!isCsv) { const f = S.files.find((x) => !x.error); c.data = { csv: f ? f.name : '' }; delete c.benchmark; rerender(); } }],
  ];
  if (pl.data_sources.length || isPlugin) sources.push([t('plugin'), isPlugin, () => { if (!isPlugin) { c.data = { source: { name: pl.data_sources[0] || '', params: {} } }; delete c.benchmark; rerender(); } }]);
  const dataFields = [F.seg(t('source'), sources)];
  if (isPlugin) {
    const names = [...new Set([...pl.data_sources, c.data.source.name].filter(Boolean))];
    dataFields.push(F.select(t('data_source_plugin'), 'data.source.name', names.map((n) => [n, n]), { wide: true }),
      prose(t('plugin_parameters_data_source_params_are')));
  } else if (isCsv) {
    const names = S.files.filter((f) => !f.error).map((f) => f.name);
    if (c.data.csv && !names.includes(c.data.csv)) names.push(c.data.csv);
    const f = fileInfo(c.data.csv);
    dataFields.push(names.length
      ? F.select(t('file'), 'data.csv', names.map((n) => [n, n]), { wide: true, hint: f && !f.error ? t('to', { v0: plural(f.symbols.length, 'noun_symbol_symbols'), v1: plural(f.rows, 'noun_row_rows'), v2: (f.start || '').slice(0, 10), v3: (f.end || '').slice(0, 10) }) : null, onSet: () => { delete c.benchmark; rerender(); } })
      : prose(t('the_workspace_has_no_csv_bars_yet'), h('a', { href: '#/data', text: t('add_a_file_on_the_data_page') }), '.'));
  } else {
    dataFields.push(
      F.input(t('symbols_2'), 'data.synthetic.symbols', { kind: 'list', wide: true, hint: t('comma_separated_1_to_64_unique_names'), onSet: renderBench }),
      F.input(t('bars_2'), 'data.synthetic.periods', { kind: 'int', min: 30, max: 10000, unit: t('days') }),
      F.input(t('seed'), 'data.synthetic.seed', { kind: 'int', min: 0 }),
      F.input(t('first_bar'), 'data.synthetic.start', { kind: 'date', optional: true, hint: t('default_2019_01_01') }));
  }
  dataFields.push(bench);

  const jsonParams = JSON_PARAMS[stratName] || [];
  const strat = [F.select(t('strategy'), 'strategy.name', strategies.map((s) => [s, stratLabel(s)]).concat(def ? [] : [[stratName, stratName]]), {
    wide: true, hint: STRAT_DESC[stratName] || tk('strategy_desc', stratName, def && def.description ? def.description.replace(/``?/g, '') : null),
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
      placeholder: v == null ? (DEC_PARAMS.includes(k) ? t('no_limit') : t('all')) : undefined, hint: STRAT_HELP[k] || paramHelp(k) || (v == null ? null : cur == null ? t('default', { v0: fmtVal(v) }) : null),
      wide: v == null || typeof v === 'string',
    }));
  }
  if (jsonParams.length) strat.push(prose(t('this_strategy_s_structured_settings_are_json')));

  const slipModel = getPath(c, 'slippage.model') || 'none';
  const slipDefs = Object.fromEntries(cat.slippage_models.map((m) => [m.name, m.params]));
  const slipNames = [...cat.slippage_models.map((m) => m.name), ...pl.slippage_models];
  if (!slipNames.includes(slipModel)) slipNames.push(slipModel);
  const slippage = [F.select(t('slippage_model'), 'slippage.model', slipNames.map((n) => [n, SLIPPAGE_NAMES[n] || n]), {
    wide: true, hint: SLIPPAGE_HELP[slipModel],
    onSet: (v) => { c.slippage = slipDefs[v] ? { model: v, ...Object.fromEntries(Object.entries(slipDefs[v]).filter(([, x]) => x != null)) } : { model: v, params: {} }; rerender(); },
  })];
  for (const [k, dv] of Object.entries(slipDefs[slipModel] || {})) {
    slippage.push(F.input(paramLabel(k), 'slippage.' + k, { kind: k === 'seed' ? 'int' : 'dec', unit: paramUnit(k), min: 0, optional: dv == null, def: dv, hint: dv == null ? t('optional_empty_takes_it_from_the_data') : undefined }));
  }
  if (!slipDefs[slipModel]) slippage.push(prose(t('plugin_model_parameters_slippage_params_are')));
  const costPlugin = !!(c.costs && c.costs.model);
  const costFields = [];
  if (pl.cost_models.length || costPlugin) {
    const cn = [...new Set([...pl.cost_models, costPlugin ? c.costs.model : null].filter(Boolean))];
    costFields.push(F.select(t('cost_model'), 'costs.model', [['', t('built_in_fees')], ...cn.map((n) => [n, n])], { wide: true, onSet: (v) => { c.costs = v ? { model: v, params: {} } : {}; rerender(); } }));
  }
  if (costPlugin) costFields.push(prose(t('plugin_model_parameters_costs_params_are')));
  else costFields.push(
    F.input(t('commission'), 'costs.commission_bps', { kind: 'dec', unit: 'bps', min: 0, optional: true, def: 0 }),
    F.input(t('sell_tax'), 'costs.sell_tax_bps', { kind: 'dec', unit: 'bps', min: 0, optional: true, def: 0 }),
    F.input(t('fee_per_unit'), 'costs.per_unit', { kind: 'dec', min: 0, optional: true, def: 0 }),
    F.input(t('minimum_commission'), 'costs.min_commission', { kind: 'dec', min: 0, optional: true, def: 0 }));

  const numericParams = Object.entries(params).filter(([, v]) => typeof v === 'number').map(([k]) => k);
  const sweepOn = !!c.sweep;
  const sweep = [F.checkbox(t('sweep_parameters'), sweepOn, (on) => {
    if (!on) delete c.sweep;
    else if (numericParams.length) {
      const k = numericParams[0];
      c.sweep = { x: { param: k, values: suggestValues(params[k]) }, metric: 'sharpe' };
    } else { toast(t('this_strategy_has_no_numeric_parameters_to'), 'info'); }
    rerender();
  }, { hint: t('runs_every_combination_up_to_400_and') })];
  if (sweepOn) {
    const opts = numericParams.map((k) => [k, paramLabel(k)]);
    const vals = (axis) => F.input(t('values'), `sweep.${axis}.values`, { enc: (r) => listEnc(r).map(numOrText), dec: (v) => v.join(', '), hint: t('comma_separated') });
    sweep.push(
      F.select(t('first_parameter'), 'sweep.x.param', opts, { onSet: (v) => { c.sweep.x.values = suggestValues(params[v]); rerender(); } }), vals('x'),
      F.select(t('second_parameter'), 'sweep.y.param', [['', t('none')], ...opts], {
        onSet: (v) => { if (v) c.sweep.y.values = suggestValues(params[v]); else delete c.sweep.y; rerender(); },
      }),
      c.sweep.y ? vals('y') : h('span'),
      F.select(t('rank_by'), 'sweep.metric', cat.sweep_metrics.map((m) => [m, humanize(m === 'cagr' ? t('cagr') : m)]), { wide: true }));
  }

  const factorOn = !!getPath(c, 'analysis.factor');
  const analysis = [F.checkbox(t('momentum_factor_panel'), factorOn, (on) => {
    if (on) setPath(c, 'analysis.factor', { type: 'momentum', lookback: 126, skip: 21, horizon: 21 });
    else delete c.analysis.factor;
    rerender();
  }, { hint: t('information_coefficient_and_quantile_returns') })];
  if (factorOn) for (const k of ['lookback', 'skip', 'horizon']) analysis.push(F.input(paramLabel(k), 'analysis.factor.' + k, { kind: 'int', min: 0, unit: t('bars') }));
  analysis.push(F.input(t('periods_per_year'), 'analysis.periods_per_year', { kind: 'int', min: 1, optional: true, def: 252 }),
    F.input(t('rolling_window'), 'analysis.rolling_window', { kind: 'int', min: 5, optional: true, def: 63, unit: t('bars') }));

  const ex = c.execution || {};
  const tidy = () => {
    if (c.execution && c.execution.type_participation && !Object.keys(c.execution.type_participation).length) delete c.execution.type_participation;
    if (c.execution && !Object.keys(c.execution).length) delete c.execution;
    if (c.exits && !Object.keys(c.exits).length) delete c.exits;
  };
  const exitPct = (label, key, o = {}) => F.input(label, 'exits.' + key, { kind: 'num', unit: '%', min: 0.01, max: o.max, optional: true, hint: o.hint, enc: pctNumber.enc, dec: pctNumber.dec, onSet: tidy });
  const orders = [
    F.select(t('when_a_stop_and_a_target_trigger'), 'execution.intrabar', [['', INTRABAR_NAMES.pessimistic], ...cat.intrabar_policies.filter((n) => n !== 'pessimistic').map((n) => [n, INTRABAR_NAMES[n] || n])], {
      wide: true, hint: t('applies_to_linked_exits_such_as_a'), onSet: tidy,
    }),
    F.checkbox(t('hold_stop_orders_in_the_app_on'), ex.emulate_conditional !== false, (on) => { setPath(c, 'execution.emulate_conditional', on ? undefined : false); tidy(); },
      { hint: t('hose_and_hnx_have_no_exchange_stop') }),
    F.input(t('stop_release_delay'), 'execution.stop_latency_bars', { kind: 'int', min: 0, max: 1000, unit: t('bars'), optional: true, def: 0, hint: t('a_stop_triggered_on_one_bar_fills'), onSet: tidy }),
    F.select(t('trailing_stop_level'), 'execution.trail_update', [['', t('after_each_bar_default')], ...cat.trail_updates.filter((n) => n !== 'completed').map((n) => [n, t('also_within_the_bar')])], { onSet: tidy, wide: true }),
    h('p', { class: 'prose', text: t('protective_exits_for_every_entry_the_strategy') }),
    exitPct(t('stop_loss'), 'stop_loss_pct', { max: 99.99 }),
    exitPct(t('take_profit'), 'take_profit_pct'),
    exitPct(t('trailing_stop'), 'trailing_pct', { max: 99.99 }),
    exitPct(t('trailing_starts_after_a_gain_of'), 'trailing_activation_pct', { hint: t('needs_a_trailing_stop') }),
    F.input(t('time_stop'), 'exits.time_stop_bars', { kind: 'int', min: 1, unit: t('bars'), optional: true, hint: t('exit_at_the_market_this_many_bars'), onSet: tidy }),
    exitPct(t('stop_moves_to_break_even_after_a'), 'breakeven_after_pct', { hint: t('needs_a_stop_loss') }),
  ];
  const fillPolicy = getPath(c, 'execution.fill.policy') || 'touch';
  const fillDefs = Object.fromEntries(cat.fill_policies.map((m) => [m.name, m.params]));
  const fills = [F.select(t('limit_order_fills'), 'execution.fill.policy', cat.fill_policies.map((m) => [m.name, FILL_NAMES[m.name] || m.name]), {
    wide: true, hint: FILL_HELP[fillPolicy],
    onSet: (v) => { if (v === 'touch') { if (c.execution) delete c.execution.fill; } else setPath(c, 'execution.fill', { policy: v, ...clone(fillDefs[v]) }); tidy(); rerender(); },
  })];
  if (fillPolicy === 'through') fills.push(F.input(t('ticks_beyond_the_limit'), 'execution.fill.through_ticks', { kind: 'int', min: 1, unit: t('ticks') }));
  if (fillPolicy === 'prob') fills.push(F.input(t('chance_of_a_fill_on_a_touch'), 'execution.fill.p', { kind: 'num', min: 0, max: 1, hint: t('0_never_fills_1_always_fills') }), F.input(t('seed'), 'execution.fill.seed', { kind: 'int', min: 0 }));
  if (fillPolicy === 'queue') fills.push(
    F.input(t('queue_ahead_of_the_order'), 'execution.fill.queue_ratio', { kind: 'num', min: 0, unit: t('volume'), hint: t('times_the_bar_s_volume_at_the') }),
    F.input(t('queue_ahead_in_shares'), 'execution.fill.queue_ahead', { kind: 'dec', min: 0, optional: true, unit: t('shares'), hint: t('optional_replaces_the_multiple_of_volume') }),
    F.input(t('share_the_order_may_take_per_bar'), 'execution.fill.perc', { kind: 'num', min: 0.01, max: 1, hint: t('of_the_volume_left_at_the_price') }));
  fills.push(...slippage,
    F.input(t('auction_imbalance'), 'execution.auction_bps', { kind: 'dec', min: 0, optional: true, def: 0, unit: 'bps', hint: t('extra_cost_on_opening_and_closing_auction'), onSet: tidy }),
    F.input(t('max_participation'), 'execution.max_participation', { kind: 'dec', min: 0, max: 1, optional: true, placeholder: t('no_limit'), hint: t('share_of_each_bar_s_volume_an'), wide: true, onSet: tidy }),
    ...cat.participation_types.map((pt) => F.input(PART_NAMES[pt] || pt, 'execution.type_participation.' + pt, { kind: 'dec', min: 0.0001, max: 1, optional: true, placeholder: t('same_as_above'), onSet: tidy })));
  const ordersOn = !!(c.exits || ex.intrabar || ex.emulate_conditional === false || ex.stop_latency_bars || ex.trail_update);
  const fillsOn = !!(ex.fill || ex.type_participation || ex.max_participation || ex.auction_bps || (c.slippage && c.slippage.model && !['none', 'fixed_bps'].includes(c.slippage.model)));
  const pctOf = (key, label, o = {}) => F.input(label, key, { kind: 'num', unit: t('a_year'), min: 0, optional: true, def: 0, enc: pctString.enc, dec: pctString.dec, ...o });
  const financing = [
    pctOf('financing.margin_apr', t('interest_on_borrowed_cash')),
    pctOf('financing.cash_apr', t('interest_on_idle_cash')),
    pctOf('financing.default_borrow', t('fee_for_borrowing_shares_to_short'), { hint: t('applies_to_every_short_position') }),
    F.checkbox(t('hold_sale_proceeds_until_they_settle'), !!(c.financing && c.financing.cash_settlement), (on) => { setPath(c, 'financing.cash_settlement', on || undefined); if (c.financing && !Object.keys(c.financing).length) delete c.financing; },
      { hint: t('cash_from_a_sale_is_spendable_only') }),
    F.input(t('initial_margin'), 'margin.initial', { kind: 'num', unit: '%', min: 0.01, max: 100, optional: true, enc: pctString.enc, dec: pctString.dec, hint: t('share_of_a_position_s_value_you'), onSet: () => { if (c.margin && !Object.keys(c.margin).length) delete c.margin; } }),
    F.input(t('maintenance_margin'), 'margin.maintenance', { kind: 'num', unit: '%', min: 0.01, max: 100, optional: true, enc: pctString.enc, dec: pctString.dec, hint: t('positions_are_liquidated_below_this_level'), onSet: () => { if (c.margin && !Object.keys(c.margin).length) delete c.margin; } }),
  ];
  const financingOn = !!(c.financing || c.margin);
  const boardOn = (key) => { if (ex[key] === true) ex[key] = {}; return ex[key] != null && ex[key] !== false; };
  const board = (key, label, hint, fields) => [
    F.checkbox(label, boardOn(key), (on) => { setPath(c, 'execution.' + key, on ? {} : undefined); tidy(); rerender(); }, { hint }),
    ...(boardOn(key) ? fields : [])];
  const bps = (key, hint) => F.input(t('discount'), 'execution.' + key + '.discount_bps', { kind: 'dec', min: 0, max: 9999, unit: 'bps', optional: true, def: 0, hint });
  const share = (key, label, hint, field = 'participation') => F.input(label, 'execution.' + key + '.' + field, { kind: 'dec', min: 0.0001, max: 1, optional: true, placeholder: t('no_limit'), hint });
  const venue = [
    F.select(t('position_accounting'), 'account.oms', [['', t('netting_default')], ...cat.oms_modes.filter((m) => m !== 'netting').map((m) => [m, humanize(m)])], {
      wide: true, hint: t('netting_keeps_one_position_per_symbol_hedging') }),
    ...board('plo', t('hnx_post_close_orders_plo'), t('priceless_orders_on_hnx_that_fill_after'),
      [share('plo', t('share_of_bar_volume'), t('caps_a_bar_s_post_close_fills'))]),
    ...board('negotiated', t('negotiated_put_through_orders'), t('orders_traded_off_the_board_at_an'),
      [bps('negotiated', t('what_the_counterparty_asks_relative_to_the')), share('negotiated', t('share_of_bar_volume'), t('caps_one_order_s_fill_empty_fills'), 'cap_adv')]),
    ...board('odd_lot', t('odd_lot_board'), t('limit_orders_below_one_board_lot_trade'),
      [bps('odd_lot', t('shifts_the_tape_against_the_order_so')), share('odd_lot', t('share_of_bar_volume'), t('caps_a_bar_s_odd_lot_fills'))]),
    F.input(t('order_rejection_chance'), 'execution.reject_prob', { kind: 'num', min: 0, max: 1, optional: true, def: 0, hint: t('each_order_is_refused_by_the_venue'), onSet: tidy }),
    F.input(t('rejection_seed'), 'execution.reject_seed', { kind: 'int', min: 0, optional: true, def: 0, hint: t('the_same_seed_refuses_the_same_orders'), onSet: tidy }),
  ];
  const venueOn = !!(getPath(c, 'account.oms') === 'hedging' || ex.plo || ex.negotiated || ex.odd_lot || ex.reject_prob);
  const out = [
    group(t('run'), [F.input(t('title'), 'title', { wide: true })]),
    group(t('data'), dataFields),
    group(t('strategy'), strat),
    group(t('account'), [
      // optional like on the server: an empty field runs with the backend's default
      F.input(t('initial_cash'), 'account.initial_cash', { kind: 'dec', min: 0, optional: true, def: Number(backendCash()) }),
      F.input(t('max_leverage'), 'account.max_leverage', { kind: 'dec', min: 0, optional: true, def: 1, unit: '\u00d7' }),
      F.bool(t('allow_short_selling'), 'account.allow_short')]),
    group(t('financing_and_margin'), financing, { collapsible: true, open: financingOn, summary: financingOn ? t('on') : t('off') }),
    group(t('costs'), costFields),
    group(t('orders_and_exits'), orders, { collapsible: true, open: ordersOn, summary: ordersOn ? t('on') : t('default_2') }),
    group(t('fills_and_slippage'), fills, { collapsible: true, open: fillsOn, summary: fillsOn ? t('changed') : t('default_2') }),
    group(t('boards_and_venue'), venue, { collapsible: true, open: venueOn, summary: venueOn ? t('on') : t('default_2') }),
    group(t('parameter_sweep'), sweep, { collapsible: true, open: sweepOn, summary: sweepOn ? t('on') : t('off') }),
    group(t('analysis'), analysis, { collapsible: true, open: factorOn }),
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
    items.push(d.csv ? (f && !f.error ? t('bars_from_to', { csv: d.csv, v0: plural(f.symbols.length, 'noun_symbol_symbols'), v1: plural(f.rows, 'noun_row_rows'), v2: (f.start || '').slice(0, 10), v3: (f.end || '').slice(0, 10) }) : t('bars_from', { csv: d.csv })) : t('choose_a_workspace_csv_file'));
  } else if (d.source) items.push(t('bars_from_the_data_source_plugin', { v0: d.source.name || 'selected' }));
  else if (d.synthetic) {
    const syn = d.synthetic, syms = syn.symbols || [];
    items.push(t('seed_2', { v0: plural(syms.length, 'noun_synthetic_symbol_synthetic_symbols'), v1: syms.join(', '), v2: plural(syn.periods || 0, 'noun_daily_bar_daily_bars'), v3: seedText(syn.seed), v4: syn.start ? t('from', { v0: String(syn.start).slice(0, 10) }) : '' }));
  }
  const acct = c.account || {};
  items.push(t('starts_with_in_cash', { v0: fmtNum(Number(acct.initial_cash ?? backendCash()), 0), v1: acct.max_leverage ? t('leverage_up_to', { v0: localDec(acct.max_leverage) }) : '', v2: acct.allow_short ? t('short_selling_allowed') : t('long_only_2') }));
  const costs = c.costs || {};
  const slip = c.slippage || { model: 'none' };
  const slipBits = Object.entries(slip).filter(([k]) => k !== 'model' && k !== 'params').map(([k, v]) => `${paramLabel(k).toLowerCase()} ${localDec(v)}`);
  const slipText = slip.model === 'fixed_bps' ? t('bps_fixed_slippage', { v0: localDec(slip.bps) }) : slip.model === 'sqrt_impact' ? t('square_root_impact_slippage_coefficient', { v0: localDec(slip.coefficient) }) : slip.model === 'none' ? t('no_slippage') : t('slippage_2', { v0: (SLIPPAGE_NAMES[slip.model] || slip.model).toLowerCase(), v1: slipBits.length ? ` (${slipBits.join(', ')})` : '' });
  items.push(costs.model ? t('costs_from_the_plugin', { model: costs.model, slipText }) : `${costs.commission_bps ? t('bps_commission', { v0: localDec(costs.commission_bps) }) : t('no_commission')}${costs.sell_tax_bps ? t('bps_sell_tax', { v0: localDec(costs.sell_tax_bps) }) : ''}, ${slipText}.`);
  items.push(c.benchmark ? t('compared_with_bought_and_held', { benchmark: c.benchmark }) : t('no_benchmark'));
  const ex = c.execution || {}, xt = c.exits || {};
  const pc = (v) => `${fmtVal(trimNum(Number(v) * 100))}%`;
  const exitBits = [xt.stop_loss_pct && t('a_stop_loss_below_the_entry', { v0: pc(xt.stop_loss_pct) }), xt.take_profit_pct && t('a_take_profit_above_it', { v0: pc(xt.take_profit_pct) }),
    xt.trailing_pct && t('a_trailing_stop', { v0: pc(xt.trailing_pct), v1: xt.trailing_activation_pct ? t('that_starts_after_a_gain', { v0: pc(xt.trailing_activation_pct) }) : '' }), xt.time_stop_bars && t('an_exit_after', { v0: plural(xt.time_stop_bars, 'noun_bar_bars') }),
    xt.breakeven_after_pct && t('a_stop_moved_to_break_even_after', { v0: pc(xt.breakeven_after_pct) })].filter(Boolean);
  if (exitBits.length) items.push(t('every_entry_gets', { v0: exitBits.join(', ') }));
  if (ex.intrabar && ex.intrabar !== 'pessimistic') items.push(t('when_a_stop_and_a_target_trigger_2', { v0: INTRABAR_TEXT[ex.intrabar] || ex.intrabar }));
  else if (exitBits.length) items.push(t('when_a_stop_and_a_target_trigger_3', { pessimistic: INTRABAR_TEXT.pessimistic }));
  if (ex.emulate_conditional === false) items.push(t('stop_orders_are_rejected_on_venues_that'));
  if (ex.stop_latency_bars) items.push(t('a_triggered_stop_fills_later', { v0: plural(ex.stop_latency_bars, 'noun_bar_bars') }));
  if (ex.trail_update === 'intrabar') items.push(t('trailing_stops_also_move_with_the_current'));
  const fp = ex.fill;
  if (fp && fp.policy === 'through') items.push(t('limit_orders_fill_only_when_the_price', { v0: plural(fp.through_ticks || 1, 'noun_tick_ticks') }));
  if (fp && fp.policy === 'prob') items.push(t('a_touched_limit_order_fills_with_a', { v0: fmtVal(fp.p), v1: fmtVal(fp.seed ?? 0) }));
  if (fp && fp.policy === 'queue') items.push(t('limit_orders_wait_behind_then_take_up', { v0: fp.queue_ahead != null ? t('shares_2', { v0: localDec(fp.queue_ahead) }) : t('the_bar_s_volume_at_the_price', { v0: fmtVal(fp.queue_ratio ?? 1) }), v1: pc(fp.perc ?? 1) }));
  const tp = Object.entries(ex.type_participation || {}).map(([k, v]) => `${(PART_NAMES[k] || k).toLowerCase()} ${pc(v)}`);
  if (tp.length) items.push(t('share_of_bar_volume_an_order_may', { v0: tp.join(', ') }));
  if (c.financing || c.margin) items.push(t('financing_and_margin_rules_are_on', { v0: c.financing && c.financing.cash_settlement ? t('with_sale_proceeds_held_until_they_settle') : '' }));
  if (acct.oms === 'hedging') items.push(t('positions_are_kept_as_separate_long_and'));
  if (ex.plo) items.push(t('hnx_post_close_orders_fill_at_the', { v0: ex.plo.participation ? t('up_to_of_the_bar_s_volume', { v0: pc(ex.plo.participation) }) : '' }));
  if (ex.negotiated) items.push(t('negotiated_orders_trade_off_the_board_at', { v0: fmtVal(ex.negotiated.discount_bps || 0), v1: ex.negotiated.cap_adv ? t('and_takes_up_to_of_the_bar', { v0: pc(ex.negotiated.cap_adv) }) : '' }));
  if (ex.odd_lot) items.push(t('odd_lots_trade_on_their_own_board', { v0: fmtVal(ex.odd_lot.discount_bps || 0), v1: ex.odd_lot.participation ? t('up_to_of_the_bar_s_volume', { v0: pc(ex.odd_lot.participation) }) : '' }));
  if (ex.reject_prob) items.push(t('the_venue_refuses_of_orders_at_random', { v0: pc(ex.reject_prob), v1: fmtVal(ex.reject_seed ?? 0) }));
  if (s.name === 'pipeline') items.push(t('the_pipeline_runs_schedule_selection'));
  if (s.name === 'executor_controller') items.push(t('the_controller_starts_the_configured_executor'));
  if (s.name === 'framework') items.push(t('the_framework_turns_the_alpha_s_insights'));
  if (s.name === 'nested') items.push(t('the_outer_strategy_decides_on_daily_bars'));
  if (c.sweep && c.sweep.x) {
    const nx = (c.sweep.x.values || []).length, ny = c.sweep.y ? (c.sweep.y.values || []).length : 1;
    items.push(t('sweeps_ranked_by_with_the_best_sharpe', { v0: paramLabel(c.sweep.x.param).toLowerCase(), v1: c.sweep.y ? t('and', { v0: paramLabel(c.sweep.y.param).toLowerCase() }) : '', v2: plural(nx * ny, 'noun_run_runs'), v3: c.sweep.metric || 'sharpe', v4: fmtInt(nx * ny) }));
  }
  if (getPath(c, 'analysis.factor')) items.push(t('adds_a_momentum_factor_panel'));
  return { title: t('backtest', { v0: stratLabel(s.name), v1: ps.length ? ` (${ps.join(', ')})` : '' }), items };
}
const metricMap = (r) => Object.fromEntries(r.payload.metrics.map((m) => [m.key, m]));
const backtestPage = (box, intent) => configPage(box, intent, {
  key: 'backtest', title: t('backtest_2'), noun: 'backtest', action: t('run_backtest'), busy: t('running_backtest'),
  lede: t('event_driven_bars_with_next_bar_fills'),
  path: '/api/backtest',
  exports: [{ label: t('download_report'), path: '/api/backtest/html', suffix: '' }, { label: t('download_tearsheet'), path: '/api/backtest/tearsheet', suffix: '-tearsheet' }],
  defaults: DEFAULT_BACKTEST,
  presets: () => ({
    [t('default_2')]: DEFAULT_BACKTEST(),
    ...Object.fromEntries(Object.keys(S.catalog.demos.backtests).map((k) => [t('demo', { v0: humanize(k) }), backtestDemo(k)])),
    [t('pipeline_demo')]: { ...DEFAULT_BACKTEST(), title: t('algo_pipeline_monthly_top_2_momentum_risk'), strategy: { name: 'pipeline', params: clone(STRATEGY_STARTERS.pipeline) } },
    [t('executor_controller_demo')]: { ...DEFAULT_BACKTEST(), title: t('executor_controller_position_with_stop_target'), strategy: { name: 'executor_controller', params: clone(STRATEGY_STARTERS.executor_controller) } },
    [t('exits_demo')]: { ...DEFAULT_BACKTEST(), title: t('sma_crossover_with_stop_target_and_trailing'), exits: { stop_loss_pct: 0.05, take_profit_pct: 0.12, trailing_pct: 0.06 } },
    [t('alpha_framework_demo')]: { ...DEFAULT_BACKTEST(), title: t('alpha_framework_momentum_equal_weights'), strategy: { name: 'framework', params: clone(STRATEGY_STARTERS.framework) } },
    [t('nested_execution_demo')]: { ...DEFAULT_BACKTEST(), title: t('nested_execution_sma_crossover_worked_by_twap'), strategy: { name: 'nested', params: clone(STRATEGY_STARTERS.nested) } },
    [t('boards_and_venue_demo')]: { ...DEFAULT_BACKTEST(), title: t('sma_crossover_with_a_hedging_account_and'), account: { ...DEFAULT_BACKTEST().account, allow_short: true, oms: 'hedging' }, execution: { reject_prob: 0.02, reject_seed: 7 } },
  }),
  actions: (r, cfg) => [h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => go('optimize', { config: optimizeFrom(cfg) }) }, t('optimize_parameters'))],
  form: backtestForm, describe: describeBacktest,
  headline: (r) => { const m = metricMap(r); return t('return_sharpe', { v0: fmtMetric(m.total_return), v1: fmtMetric(m.sharpe) }); },
});

// ---------------------------------------------------------------- regimes page
const REGIME_VOL = lazy(() => ([['realized_vol', t('realised_volatility')], ['atr_pct', t('atr_of_price')], ['garch', 'GARCH(1,1)']]));
const REGIME_DIR = lazy(() => ([['efficiency_ratio', t('efficiency_ratio')], ['adx', t('adx')], ['variance_ratio', t('variance_ratio')], ['hurst', t('hurst_exponent')], ['regression_r2', t('regression_r')]]));
const REGIME_STRATEGIES = lazy(() => ({
  trend: { label: t('trend_following_sma_crossover'), make: () => ({ name: 'sma_crossover', params: { fast: 10, slow: 40 } }), params: [['fast', t('fast_window')], ['slow', t('slow_window')]] },
  reversion: { label: t('mean_reversion_z_score'), make: () => ({ name: 'zscore_reversion', params: { window: 20, entry: 1.5, exit: 0.3, long_only: true } }), params: [['window', t('window')], ['entry', t('entry_z_score')]] },
}));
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
  const dataFields = [F.seg(t('source'), [
    [t('synthetic_index'), !isCsv, () => { if (isCsv) { c.data = { synthetic: { symbols: [c.symbol || 'IDX'], periods: 3000, seed: 21 } }; dropStudy(); rerender(); } }],
    [t('workspace_csv'), isCsv, () => { if (!isCsv) { const f = S.files.find((x) => !x.error); c.data = { csv: f ? f.name : '' }; c.symbol = f ? (f.symbols || [])[0] : undefined; dropStudy(); rerender(); } }],
  ])];
  if (isCsv) {
    const names = S.files.filter((f) => !f.error).map((f) => f.name);
    if (c.data.csv && !names.includes(c.data.csv)) names.push(c.data.csv);
    if (!names.length) dataFields.push(prose(t('the_workspace_has_no_csv_bars_yet'), h('a', { href: '#/data', text: t('add_a_file_on_the_data_page') }), '.'));
    else {
      dataFields.push(F.select(t('file'), 'data.csv', names.map((n) => [n, n]), { wide: true, onSet: () => { c.symbol = fileSymbols()[0]; dropStudy(); rerender(); } }));
      dataFields.push(F.select(t('symbol'), 'symbol', fileSymbols().map((s) => [s, s]), { wide: true }));
    }
  } else {
    dataFields.push(
      F.input(t('symbol'), 'symbol', { onSet: (v) => { if (v) setPath(c, 'data.synthetic.symbols', [v]); } }),
      F.input(t('bars_2'), 'data.synthetic.periods', { kind: 'int', min: 30, max: 10000, unit: t('days'), onSet: () => dropStudy() }),
      F.input(t('data_seed'), 'data.synthetic.seed', { kind: 'int', min: 0 }));
  }

  const regime = [
    F.select(t('volatility_measure'), 'spec.volatility', REGIME_VOL),
    F.input(t('volatility_window'), 'spec.vol_window', { kind: 'int', min: 2, optional: true, def: 20, unit: t('bars') }),
    F.select(t('direction_measure'), 'spec.direction', REGIME_DIR),
    F.input(t('direction_window'), 'spec.dir_window', { kind: 'int', min: 2, optional: true, def: 20, unit: t('bars') }),
    F.input(t('high_volatility_quantile'), 'spec.vol_quantile', { kind: 'num', min: 0.01, max: 0.99, optional: true, def: 0.7 }),
    F.input(t('trending_quantile'), 'spec.dir_quantile', { kind: 'num', min: 0.01, max: 0.99, optional: true, def: 0.55 }),
    F.input(t('hysteresis'), 'spec.hysteresis', { kind: 'num', min: 0, max: 0.49, optional: true, def: 0.05 }),
    F.input(t('minimum_spell'), 'spec.min_duration', { kind: 'int', min: 1, optional: true, def: 5, unit: t('bars') }),
    F.input(t('percentile_window'), 'spec.percentile_window', { kind: 'int', min: 10, optional: true, def: 252, unit: t('bars'), wide: true, hint: t('ranks_use_only_this_many_past_bars') }),
  ];

  const span = regimeSpan(c);
  const needSpan = () => { toast(t('choose_data_with_known_dates_before_adding')); rerender(); };
  const hmm = [F.checkbox(t('fit_a_gaussian_hidden_markov_model'), !!c.hmm, (on) => {
    if (!on) delete c.hmm;
    else if (!span) return needSpan();
    else c.hmm = { n_states: 2, features: ['ret', 'vol'], train_end: isoAt(span, 0.5) };
    rerender();
  }, { hint: c.hmm ? t('fitted_up_to_probabilities_are_filtered_so', { v0: String(c.hmm.train_end || t('the_end_of_the_sample')).slice(0, 10) }) : null })];
  if (c.hmm) hmm.push(F.input(t('states'), 'hmm.n_states', { kind: 'int', min: 2, max: 6 }));
  const jump = [F.checkbox(t('fit_a_statistical_jump_model'), !!c.jump, (on) => {
    if (!on) delete c.jump;
    else if (!span) return needSpan();
    else c.jump = { n_states: 2, jump_penalty: 50, train_end: isoAt(span, 0.5) };
    rerender();
  }, { hint: c.jump ? t('centroids_fitted_up_to_labels_are_assigned', { v0: String(c.jump.train_end || t('the_end_of_the_sample')).slice(0, 10) }) : null })];
  if (c.jump) jump.push(
    F.input(t('states'), 'jump.n_states', { kind: 'int', min: 2, max: 4 }),
    F.input(t('jump_penalty'), 'jump.jump_penalty', { kind: 'num', min: 0, hint: t('0_is_k_means_larger_values_give') }));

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
  strategies.push(F.checkbox(t('trade_level_analysis'), !!c.trades, (on) => {
    if (!on) delete c.trades;
    else if (!Object.keys(c.strategies).length) { toast(t('turn_on_a_strategy_first')); }
    else c.trades = { risk: 'atr:14', indicators: { er: 'efficiency_ratio:20', vol: 'realized_volatility:20' }, bins: 5, heatmap: ['vol', 'er'] };
    rerender();
  }, { hint: t('r_multiples_indicator_bins_and_a_heatmap') }));

  const valid = [F.checkbox(t('walk_forward_validation_and_holdout'), !!c.validation, (on) => {
    if (!on) delete c.validation;
    else if (!span) return needSpan();
    else {
      c.validation = { indicator: 'efficiency_ratio:20', percentile_window: 252, first_is_end: isoAt(span, 0.45), step: Math.max(21, Math.round(span.bars * 0.08)), holdout_start: isoAt(span, 0.85), random: { n: 1000, preserve: 'spells' } };
      const first = Object.keys(c.strategies)[0];
      if (first) c.validation.strategy = first;
    }
    rerender();
  }, { hint: c.validation ? t('the_holdout_can_be_evaluated_once_per') : null })];
  if (c.validation) valid.push(
    F.input(t('filter_indicator'), 'validation.indicator', { wide: true, hint: t('a_feature_spec_such_as_efficiency_ratio') }),
    F.input(t('first_in_sample_end'), 'validation.first_is_end', { kind: 'date' }),
    F.input(t('holdout_start'), 'validation.holdout_start', { kind: 'date' }),
    F.input(t('step'), 'validation.step', { kind: 'int', min: 1, unit: t('bars') }));

  return [
    group(t('run'), [F.input(t('title'), 'title', { wide: true }), F.input(t('seed'), 'seed', { kind: 'int', min: 0 })]),
    group(t('data'), dataFields),
    group(t('regime_definition'), regime),
    group(t('hidden_markov_model'), hmm, { collapsible: true, open: !!c.hmm, summary: c.hmm ? t('on') : t('off') }),
    group(t('statistical_jump_model'), jump, { collapsible: true, open: !!c.jump, summary: c.jump ? t('on') : t('off') }),
    group(t('strategies'), strategies, { collapsible: true, open: Object.keys(c.strategies).length > 0, summary: Object.keys(c.strategies).length ? t('on_2', { v0: Object.keys(c.strategies).length }) : t('off') }),
    group(t('validation'), valid, { collapsible: true, open: !!c.validation, summary: c.validation ? t('on') : t('off') }),
  ];
}
function describeRegime(c) {
  const sp = c.spec || {};
  const lab = (list, v) => (list.find(([k]) => k === v) || [v, v || t('n_a')])[1];
  const d = c.data || {};
  const src = d.csv !== undefined ? t('from_2', { v0: c.symbol || t('the_first_symbol'), v1: d.csv || t('a_workspace_file') }) : t('seed_3', { v0: c.symbol || 'IDX', v1: plural(getPath(c, 'data.synthetic.periods') || 0, 'noun_synthetic_daily_bar_synthetic_daily_bars'), v2: seedText(getPath(c, 'data.synthetic.seed')) });
  const items = [
    t('data_2', { src }),
    t('volatility_over_bars_high_above_the_quantile', { v0: lab(REGIME_VOL, sp.volatility).toLowerCase(), v1: sp.vol_window || 20, v2: fmtVal(sp.vol_quantile ?? 0.7) }),
    t('direction_over_bars_trending_above_the', { v0: lab(REGIME_DIR, sp.direction).toLowerCase(), v1: sp.dir_window || 20, v2: fmtVal(sp.dir_quantile ?? 0.55) }),
    t('ranks_use_the_past_bars_only_spells', { v0: fmtInt(sp.percentile_window || 252), v1: sp.min_duration || 5 }),
  ];
  if (c.hmm) items.push(t('fits_a_state_hidden_markov_model_on', { n_states: c.hmm.n_states, v0: String(c.hmm.train_end).slice(0, 10) }));
  if (c.jump) items.push(t('fits_a_state_jump_model_with_penalty', { n_states: c.jump.n_states, v0: localDec(c.jump.jump_penalty) }));
  const strats = Object.keys(c.strategies || {});
  if (strats.length) items.push(t('tests_inside_each_regime', { v0: strats.map((k) => REGIME_STRATEGIES[k] ? REGIME_STRATEGIES[k].label.toLowerCase() : k).join(t('and_2')) }));
  if (c.validation) items.push(t('validates_walk_forward_from_and_holds_out', { v0: String(c.validation.first_is_end).slice(0, 10), v1: String(c.validation.holdout_start).slice(0, 10) }));
  return { title: t('classify_market_regimes_by_direction_and'), items };
}
const REGIME_KPIS = ['switches', 'switches_single', 'mean_spell', 'short_spells', 'wf_sharpe', 'random_p'];
const regimePage = (box, intent) => configPage(box, intent, {
  key: 'regime', title: t('regimes'), noun: t('regime_study'), action: t('run_regime_study'), busy: t('running_regime_study'),
  lede: t('direction_and_volatility_regimes_from_causal'),
  path: '/api/regime-study', exports: [{ label: t('download_report'), path: '/api/regime-study/html', suffix: '' }],
  defaults: () => demo('regime'), presets: () => ({ [t('regime_study_demo')]: demo('regime') }),
  form: regimeForm, describe: describeRegime,
  headline: (r) => { const m = metricMap(r); return t('switches_out_of_sample_sharpe', { v0: fmtMetric(m.switches), v1: fmtMetric(m.wf_sharpe) }); },
});

// ---------------------------------------------------------------- reinforcement learning page
const RL_BOOK = ['vietquant/Execution-v0', 'vietquant/MarketMaking-v0'];
const RL_AGENT_PARAMS = lazy(() => ({
  random: [],
  q_learning: [['bins', t('bins'), 1], ['alpha', t('learning_rate')], ['gamma', t('discount')], ['epsilon_decay', t('exploration_decay')]],
  sarsa: [['bins', t('bins'), 1], ['alpha', t('learning_rate')], ['gamma', t('discount')], ['epsilon_decay', t('exploration_decay')]],
  linear_q: [['degree', t('polynomial_degree'), 1], ['alpha', t('learning_rate')], ['gamma', t('discount')], ['epsilon_decay', t('exploration_decay')]],
  reinforce: [['degree', t('polynomial_degree'), 1], ['alpha', t('learning_rate')], ['gamma', t('discount')]],
  cem: [['degree', t('polynomial_degree'), 1], ['population', t('population'), 4], ['rollouts_per_candidate', t('rollouts_per_candidate'), 1]],
}));
const RL_AGENT_NAMES = lazy(() => ({ random: t('random'), q_learning: t('tabular_q_learning'), sarsa: t('sarsa'), linear_q: t('linear_q_learning'), reinforce: t('reinforce'), cem: t('cross_entropy_method') }));
const RL_AGENT_DEFAULTS = {
  random: {},
  q_learning: { bins: 4, alpha: 0.1, gamma: 0.9, epsilon_decay: 0.995 },
  sarsa: { bins: 4, alpha: 0.1, gamma: 0.9, epsilon_decay: 0.995 },
  linear_q: { degree: 1, alpha: 0.05, gamma: 0.9, epsilon_decay: 0.998 },
  reinforce: { alpha: 0.1, gamma: 0.95 },
  cem: { population: 16, rollouts_per_candidate: 2 },
};
const RL_BAR_DATA = (seed, symbols) => ({ synthetic: { symbols, periods: 1500, seed } });
const RL_ENV_NAMES = lazy(() => ({ 'vietquant/Trading-v0': t('trading'), 'vietquant/Portfolio-v0': t('portfolio_allocation'), 'vietquant/Execution-v0': t('order_execution'), 'vietquant/MarketMaking-v0': t('market_making') }));
/** Per-environment starting points: the same configurations as examples/lab/rl_*.json. */
const RL_ENV_DEFAULTS = lazy(() => ({
  'vietquant/Trading-v0': () => demo('rl'),
  'vietquant/Portfolio-v0': () => ({
    title: t('rl_portfolio_cross_entropy_method_on_four'), seed: 7,
    env: { id: 'vietquant/Portfolio-v0', config: { data: RL_BAR_DATA(5, ['AAA', 'BBB', 'CCC', 'DDD']), features: ['returns:5', 'realized_volatility:21'], weights: 'long_only', rebalance_every: 5, commission_bps: 2, slippage_bps: 1, episode_length: 60, random_start: true } },
    split: { train_end: '2021-12-31T00:00:00Z' },
    wrappers: [{ name: 'normalize', clip: 3, episodes: 5 }],
    agent: { name: 'cem', params: { population: 16, rollouts_per_candidate: 2, degree: 2 } },
    train: { episodes: 1600, eval_every: 160, eval_episodes: 10 },
    evaluate: { episodes: 30, baselines: ['equal_weight', 'inverse_volatility', 'random'], n_boot: 1000 },
  }),
  'vietquant/Execution-v0': () => ({
    title: t('rl_execution_reinforce_buying_60_units_in'), seed: 3,
    env: { id: 'vietquant/Execution-v0', config: { side: 'buy', quantity: 60, horizon_s: 20, decision_ms: 1000 } },
    agent: { name: 'reinforce', params: { alpha: 0.1, bounds: 'observed' } },
    train: { episodes: 1500, eval_every: 150, eval_episodes: 10 },
    evaluate: { episodes: 30, baselines: ['twap', 'aggressive', 'passive', 'random'], n_boot: 1000 },
  }),
  'vietquant/MarketMaking-v0': () => ({
    title: t('rl_market_making_cross_entropy_method_in'), seed: 3,
    env: { id: 'vietquant/MarketMaking-v0', config: { episode_s: 30, decision_ms: 500, order_size: 5, max_inventory: 50 } },
    agent: { name: 'cem', params: { population: 16, rollouts_per_candidate: 2, bounds: 'observed' } },
    train: { episodes: 800, eval_every: 80, eval_episodes: 10 },
    evaluate: { episodes: 30, baselines: ['avellaneda_stoikov', 'inventory_skew', 'fixed_spread', 'random'], n_boot: 1000 },
  }),
}));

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

  const envFields = [F.select(t('environment'), 'env.id', envIds.map((id) => [id, RL_ENV_NAMES[id] || id]), {
    wide: true, hint: info ? tk('env', envId.replace(/[^A-Za-z0-9]+/g, '_'), info.summary) : null,
    onSet: (v) => { if (!RL_ENV_DEFAULTS[v]) return; const next = RL_ENV_DEFAULTS[v](); next.title = next.title || c.title; st.cfg = next; rerender(); },
  })];
  if (envId === 'vietquant/Execution-v0') {
    envFields.push(F.select(t('side'), 'env.config.side', [['buy', t('buy')], ['sell', t('sell')]]), num(t('quantity'), 'env.config.quantity', { min: 1 }),
      num(t('horizon'), 'env.config.horizon_s', { min: 1, max: 600, unit: 's' }), int(t('decision_interval'), 'env.config.decision_ms', { min: 100, unit: 'ms' }));
  } else if (envId === 'vietquant/MarketMaking-v0') {
    envFields.push(num(t('episode_length'), 'env.config.episode_s', { min: 1, max: 600, unit: 's' }), int(t('decision_interval'), 'env.config.decision_ms', { min: 100, unit: 'ms' }),
      num(t('order_size'), 'env.config.order_size', { min: 1 }), num(t('max_inventory'), 'env.config.max_inventory', { min: 1 }), num(t('inventory_penalty'), 'env.config.inventory_penalty', { min: 0, optional: true }));
  } else if (envId === 'vietquant/Trading-v0' || envId === 'vietquant/Portfolio-v0') {
    envFields.push(int(t('bars_2'), 'env.config.data.synthetic.periods', { min: 300, max: 5000, unit: t('days') }), int(t('data_seed'), 'env.config.data.synthetic.seed', { min: 0 }),
      num(t('commission'), 'env.config.commission_bps', { min: 0, unit: 'bps' }), num(t('slippage'), 'env.config.slippage_bps', { min: 0, unit: 'bps' }),
      int(t('episode_length'), 'env.config.episode_length', { min: 5, max: 1000, unit: t('bars') }),
      F.input(t('train_until'), 'split.train_end', { kind: 'date' }),
      F.input(t('test_from'), 'split.test_start', { kind: 'date', optional: true, hint: t('default_the_first_bar_after_training') }),
      prose(t('synthetic_daily_bars_start_on_2019_01')));
  } else envFields.push(prose(t('this_environment_s_settings_are_edited_as')));

  const agentName = c.agent.name;
  const agentIds = Object.keys(RL_AGENT_PARAMS).filter((a) => cat.agents.includes(a));
  if (!agentIds.includes(agentName)) agentIds.push(agentName);
  const agentFields = [F.select(t('algorithm'), 'agent.name', agentIds.map((a) => [a, RL_AGENT_NAMES[a] || a]), {
    wide: true, hint: t('more_agents_are_available_from_the_command'),
    onSet: (v) => {
      c.agent = { name: v, params: { ...clone(RL_AGENT_DEFAULTS[v] || {}), ...(isBook ? { bounds: 'observed' } : {}) } };
      const per = v === 'cem' ? (c.agent.params.population || 16) * (c.agent.params.rollouts_per_candidate || 1) : 1;
      c.train.episodes = Math.max(per, Math.round((c.train.episodes || 100) / per) * per);
      rerender();
    },
  })];
  for (const [key, label, min] of RL_AGENT_PARAMS[agentName] || []) agentFields.push((min ? int : num)(label, 'agent.params.' + key, { min: min || 0, optional: true }));
  if (agentName === 'cem') agentFields.push(prose(t('training_episodes_must_be_a_multiple_of')));

  const train = [
    int(t('training_episodes'), 'train.episodes', { min: 1, max: S.catalog.limits.rl_max_train_episodes }),
    int(t('validate_every'), 'train.eval_every', { min: 0, unit: t('episodes'), hint: t('greedy_evaluation_on_training_data_0_turns') }),
    int(t('validation_episodes'), 'train.eval_episodes', { min: 2, max: 20 }),
  ];
  const chosen = new Set((c.evaluate.baselines || []).map((b) => (typeof b === 'string' ? b : b.name)));
  const evalFields = [int(t('test_episodes'), 'evaluate.episodes', { min: 2, max: S.catalog.limits.rl_max_eval_episodes }), int(t('bootstrap_resamples'), 'evaluate.n_boot', { min: 100, max: 5000 })];
  for (const name of info ? info.baselines : []) {
    evalFields.push(F.checkbox(baselineLabel(name, true), chosen.has(name), (on) => {
      const list = (c.evaluate.baselines || []).filter((b) => (typeof b === 'string' ? b : b.name) !== name);
      if (on) list.push(name);
      if (!list.length) { toast(t('keep_at_least_one_baseline_to_compare'), 'info'); rerender(); return; }
      c.evaluate.baselines = info.baselines.filter((n) => list.some((b) => (typeof b === 'string' ? b : b.name) === n));
      rerender();
    }, { wide: false }));
  }
  evalFields.push(prose(t('the_first_selected_baseline_is_the_reference')));

  const wrappers = c.wrappers ?? (c.wrappers = []);
  const has = (name) => wrappers.find((w) => w.name === name);
  const toggle = (name, make) => (on) => {
    const at = wrappers.findIndex((w) => w.name === name);
    if (on && at < 0) wrappers.push(make()); else if (!on && at >= 0) wrappers.splice(at, 1);
    rerender();
  };
  const wrapFields = [
    F.checkbox(t('normalise_observations'), !!has('normalize'), toggle('normalize', () => ({ name: 'normalize', clip: 3, episodes: 5 })), { hint: t('statistics_are_fitted_on_training_data_then') }),
    F.checkbox(t('stack_recent_observations'), !!has('frame_stack'), toggle('frame_stack', () => ({ name: 'frame_stack', k: 2 }))),
  ];
  const stack = wrappers.findIndex((w) => w.name === 'frame_stack');
  if (stack >= 0) wrapFields.push(int(t('frames'), `wrappers.${stack}.k`, { min: 1, max: 8 }));

  return [
    group(t('run'), [F.input(t('title'), 'title', { wide: true }), int(t('seed'), 'seed', { min: 0 })]),
    group(t('environment'), envFields),
    group(t('agent'), agentFields),
    group(t('training'), train),
    group(t('out_of_sample_test'), evalFields),
    group(t('observation_wrappers'), wrapFields, { collapsible: true, open: wrappers.length > 0, summary: wrappers.length ? t('on_3', { wrappersCount: wrappers.length }) : t('off') }),
  ];
}
function describeRl(c) {
  const env = (c.env && c.env.id) || '';
  const agent = (c.agent && c.agent.name) || 'random';
  const tr = c.train || {}, ev = c.evaluate || {};
  const base = (ev.baselines || []).map((b) => baselineLabel(typeof b === 'string' ? b : b.name));
  const items = [t('trains_for', { v0: plural(tr.episodes || 0, 'noun_episode_episodes'), v1: tr.eval_every ? t('checking_progress_every', { v0: fmtInt(tr.eval_every) }) : '' }),
    t('tests_on_against_with_bootstrap_resamples_for', { v0: plural(ev.episodes || 0, 'noun_fresh_episode_fresh_episodes'), v1: base.length ? base.join(', ') : t('no_baselines'), v2: fmtInt(ev.n_boot || 0) })];
  if (getPath(c, 'split.train_end')) items.push(t('training_data_ends_on_testing_uses_only', { v0: String(c.split.train_end).slice(0, 10) }));
  if ((c.wrappers || []).length) items.push(t('observation_wrappers_2', { v0: c.wrappers.map((w) => w.name.replace('_', ' ')).join(', ') }));
  return { title: t('train_on', { v0: RL_AGENT_NAMES[agent] || agent, v1: (RL_ENV_NAMES[env] || env).toLowerCase() }), items, after: t('training_runs_on_this_machine_and_can') };
}
const RL_KPIS = ['agent_return', 'best_baseline_return', 'diff_vs_best', 'p_value', 'baselines_beaten'];
const rlPage = (box, intent) => configPage(box, intent, {
  key: 'rl', title: t('reinforcement_learning'), noun: t('training_run'), action: t('train_agent'), busy: t('training_agent'),
  lede: t('train_an_agent_then_test_it_out'),
  path: '/api/rl-experiment', exports: [{ label: t('download_report'), path: '/api/rl-experiment/html', suffix: '' }],
  defaults: () => demo('rl'),
  presets: () => Object.fromEntries(Object.entries(RL_ENV_DEFAULTS).map(([id, make]) => [t('demo', { v0: RL_ENV_NAMES[id] }), make()])),
  form: rlForm, describe: describeRl,
  headline: (r) => { const m = metricMap(r); return t('agent_beats_baselines', { v0: fmtMetric(m.agent_return), v1: fmtMetric(m.baselines_beaten || { value: null, format: 'int' }) }); },
});

// ---------------------------------------------------------------- order book page
const DEFAULT_BOOK = () => ({
  title: t('synthetic_order_book'),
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
  const agent = [F.checkbox(t('quote_with_a_market_maker'), maker, (on) => {
    if (on) c.agent = { type: 'avellaneda_stoikov' }; else delete c.agent;
    rerender();
  })];
  if (maker && mmNames.length > 1) agent.push(F.select(t('market_maker'), 'agent.type', mmNames.map((n) => [n, n === 'avellaneda_stoikov' ? t('avellaneda_stoikov') : n]), { wide: true, onSet: (v) => { c.agent = v === 'avellaneda_stoikov' ? { type: v } : { type: v, params: {} }; rerender(); } }));
  if (maker && !builtinMaker) agent.push(prose(t('plugin_market_maker_parameters_agent_params')));
  if (builtinMaker) for (const [k, v] of Object.entries(cat.agent_defaults)) agent.push(F.input(paramLabel(k), 'agent.' + k, { kind: 'num', min: 0, optional: true, def: v, unit: paramUnit(k) }));
  return [
    group(t('run'), [F.input(t('title'), 'title', { wide: true })]),
    group(t('instrument'), [
      F.input(t('symbol'), 'instrument.symbol'), F.input(t('tick_size'), 'instrument.tick_size', { kind: 'dec', min: 0 }),
      F.input(t('duration'), 'duration_s', { kind: 'num', min: 1, max: cat.limits.book_max_duration_s, unit: 's' }),
      F.input(t('seed'), 'seed', { kind: 'int', min: 0 }),
      F.input(t('depth'), 'depth', { kind: 'int', min: 1, max: 200, unit: t('levels') }),
      F.input(t('snapshot_every'), 'snapshot_interval_ms', { kind: 'int', min: 10, max: 60000, unit: 'ms' })]),
    group(t('market_maker'), agent, { collapsible: true, open: maker, summary: maker ? t('on') : t('off') }),
    group(t('order_flow'), [...flow, prose(t('empty_fields_use_calibrated_defaults_hawkes'))], { collapsible: true, open: false, summary: t('advanced') }),
  ];
}
function describeBook(c) {
  const sym = getPath(c, 'instrument.symbol') || t('the_instrument');
  const items = [t('s_of_hawkes_order_flow_with_price', { v0: fmtVal(c.duration_s || 0), v1: seedText(c.seed) }),
    t('recorded_every_ms_tick_size', { v0: plural(c.depth || 0, 'noun_price_level_price_levels'), v1: fmtInt(c.snapshot_interval_ms || 0), v2: localDec(getPath(c, 'instrument.tick_size') || t('n_a')) }),
    c.agent ? t('market_maker_quotes_both_sides', { v0: c.agent.type === 'avellaneda_stoikov' ? t('an_avellaneda_stoikov') : t('the', { type: c.agent.type }) }) : t('no_market_maker')];
  return { title: t('simulate_the_order_book', { sym }), items };
}
const bookPage = (box, intent) => configPage(box, intent, {
  key: 'book', title: t('order_book'), noun: 'simulation', action: t('simulate_order_book'), busy: t('simulating_order_book'),
  lede: t('a_limit_order_book_driven_by_hawkes'),
  path: '/api/book', exports: [{ label: t('download_report'), path: '/api/book/html', suffix: '' }],
  defaults: DEFAULT_BOOK, presets: () => ({ [t('default_2')]: DEFAULT_BOOK(), [t('order_book_demo')]: demo('book') }),
  form: bookForm, describe: describeBook,
  headline: (r) => `${plural(r.payload.frames.length, 'noun_snapshot_snapshots')}, ${plural(r.payload.trades.length, 'noun_trade_trades')}`,
});

// ---------------------------------------------------------------- live page
function livePage(box, intent) {
  const st = (S.pages.live ??= { seed: 42, speed: 5, duration: 120, maker: true, running: false });
  const stage = makeStage();
  const btn = h('button', { class: 'btn btn-primary', type: 'button' });
  const state = h('span', { class: 'stream-state', role: 'status' });
  const speeds = [0.5, 1, 2, 5, 10, 25, 50, 100, 250, 1000];
  const speed = h('select', { id: 'live-speed' }, speeds.map((s) => h('option', { value: s, selected: s === st.speed }, fmtVal(s) + '\u00d7')));
  const seed = h('input', { id: 'live-seed', type: 'text', inputmode: 'numeric', class: 'num-in', value: String(st.seed), autocomplete: 'off', 'aria-describedby': 'live-seed-e' });
  const seedErr = h('div', { class: 'err', id: 'live-seed-e', hidden: true, 'aria-live': 'polite' });
  const maker = h('input', { type: 'checkbox', checked: st.maker });
  const url = () => `/api/live?seed=${encodeURIComponent(st.seed)}&speed=${encodeURIComponent(st.speed)}&duration=${encodeURIComponent(st.duration)}&maker=${st.maker ? 1 : 0}`;
  const label = () => { btn.replaceChildren(st.running ? t('stop_stream') : t('start_stream'), h('kbd', { text: MOD + '\u00a0\u21b5' })); btn.className = st.running ? 'btn' : 'btn btn-primary'; };
  const idle = () => stage.put(h('section', { class: 'plan' }, h('h2', { text: t('stream_a_simulated_order_book') }),
    h('ul', {}, h('li', { text: t('hawkes_order_flow_replayed_in_real_time', { v0: fmtVal(st.speed), seed: st.seed, duration: st.duration }) }),
      h('li', { text: st.maker ? t('an_avellaneda_stoikov_market_maker_quotes') : t('no_market_maker') }),
      h('li', { text: t('events_arrive_over_server_sent_events_from') }))));
  function start() {
    const s = Number(seed.value);
    if (!Number.isInteger(s) || s < 0) {
      seed.setAttribute('aria-invalid', 'true'); put(seedErr, icon('alert'), h('span', { text: t('enter_a_whole_number_of_0_or') })); seedErr.hidden = false;
      seed.focus(); return;
    }
    seed.removeAttribute('aria-invalid'); seedErr.hidden = true; seedErr.replaceChildren();
    st.seed = s; st.speed = Number(speed.value); st.maker = maker.checked; st.running = true;
    label();
    state.textContent = t('streaming_seed_at', { seed: st.seed, v0: fmtVal(st.speed) });
    stage.show({ kind: 'live', title: t('live_order_book_seed', { seed: st.seed }), stream_path: url() });
    announce(t('stream_started'));
  }
  function stop() {
    st.running = false;
    label();
    state.textContent = t('stream_stopped');
    idle();
    announce(t('stream_stopped'));
  }
  const toggle = () => (st.running ? stop() : start());
  btn.onclick = toggle;
  const restart = () => { if (st.running) start(); else { st.speed = Number(speed.value); st.maker = maker.checked; idle(); } };
  speed.onchange = restart; maker.onchange = restart; seed.onchange = restart;
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: t('live_stream') }), h('p', { class: 'lede', text: t('a_simulated_order_book_streamed_in_real') })),
    h('div', { class: 'toolbar' }, btn,
      h('div', { class: 'field' }, h('label', { class: 'lab', for: 'live-speed', text: t('speed') }), speed),
      h('div', { class: 'field' }, h('label', { class: 'lab', for: 'live-seed', text: t('seed') }), seed, seedErr),
      h('label', { class: 'field check' }, maker, h('span', { class: 'lab', text: t('market_maker') })), state),
    stage.root));
  st.running = false;
  label();
  state.textContent = t('not_streaming');
  idle();
  if (intent && intent.run) start();
  return { run: toggle, retheme: () => stage.retheme(), destroy: () => stage.destroy() };
}

// ---------------------------------------------------------------- market making page
const POLICY_NAMES = lazy(() => ({ tight_symmetric: t('tight_symmetric_quotes'), wide_symmetric: t('wide_symmetric_quotes'), inventory_skew: t('inventory_skew_2'), avellaneda_stoikov: t('avellaneda_stoikov') }));
const policyLabel = (n) => POLICY_NAMES[n] || humanize(n);
/** Decimals per figure, the same in the statement, the table and the bars (rewards and P&L in money). */
const MM_DIGITS = { mean_reward: 2, std_reward: 2, mean_final_pnl: 2, mean_abs_inventory: 2, mean_fills_per_step: 3 };
/** Horizontal bars from a shared zero line, drawn in HTML so labels stay at text size. */
function mmChart(title, policies, key, better) {
  const names = Object.keys(policies), vals = names.map((n) => policies[n][key]);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), span = hi - lo || 1;
  const pct = (v) => ((v - lo) / span) * 100;
  const zero = pct(0);
  const best = vals.indexOf(better === 'max' ? Math.max(...vals) : Math.min(...vals));
  return h('section', { class: 'mm-chart' }, h('h3', { text: title }), h('p', { text: better === 'max' ? t('higher_is_better') : t('lower_is_better') }),
    h('div', { class: 'bars', role: 'img', 'aria-label': `${title}: ` + names.map((n, i) => `${policyLabel(n)} ${fmtNum(vals[i], MM_DIGITS[key])}`).join(', ') },
      names.map((n, i) => h('div', { class: 'bar-row' + (i === best ? ' best' : '') },
        h('span', { class: 'bar-label' }, policyLabel(n), i === best ? h('span', { class: 'faint', text: ' ' + t('best') }) : null),
        h('span', { class: 'bar-track' },
          h('span', { class: 'bar-fill', style: `left:${Math.min(zero, pct(vals[i]))}%;width:${Math.max(0.5, Math.abs(pct(vals[i]) - zero))}%` }),
          h('span', { class: 'bar-zero', style: `left:${zero}%` })),
        h('span', { class: 'bar-val num', text: fmtNum(vals[i], MM_DIGITS[key]) })))));
}
function mmResult(r) {
  const cols = [['mean_reward', t('mean_reward')], ['std_reward', t('reward_std')], ['mean_final_pnl', t('mean_final_p_l')], ['mean_abs_inventory', t('mean_inventory')], ['mean_fills_per_step', t('fills_per_step')]];
  const ranked = Object.entries(r.policies).sort((a, b) => b[1].mean_reward - a[1].mean_reward);
  const [bestName, best] = ranked[0];
  return h('div', {},
    h('p', { class: 'statement', text: t('earned_the_highest_mean_reward_over_of', { v0: policyLabel(bestName), v1: fmtNum(best.mean_reward, MM_DIGITS.mean_reward), v2: plural(r.episodes, 'noun_episode_episodes'), v3: fmtVal(r.episode_s) }) }),
    h('p', { class: 'mono faint', style: 'margin-bottom: var(--sp-2)', text: t('seeds_to', { seed: r.seed, v0: r.seed + r.episodes - 1 }) }),
    h('p', { class: 'fine', style: 'margin: 0 0 var(--sp-4)', text: t('simulated_market_order_flow_is_generated') }),
    scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { text: t('policy') }), cols.map(([, l]) => h('th', { class: 'n', text: l })))),
      h('tbody', {}, ranked.map(([name, p]) => h('tr', {},
        h('td', {}, policyLabel(name), name === bestName ? h('span', { class: 'faint', text: t('best_reward') }) : null),
        cols.map(([k]) => h('td', { class: 'n', text: fmtNum(p[k], MM_DIGITS[k]) }))))))),
    h('div', { class: 'charts' }, mmChart(t('mean_reward'), r.policies, 'mean_reward', 'max'), mmChart(t('mean_absolute_inventory'), r.policies, 'mean_abs_inventory', 'min'), mmChart(t('fills_per_step'), r.policies, 'mean_fills_per_step', 'max')),
    h('p', { class: 'fine', text: t('these_reference_policies_are_the_baselines') }));
}
function mmPage(box, intent) {
  const lim = S.catalog.limits;
  return configPage(box, intent, {
    key: 'mm', title: t('market_making'), noun: 'evaluation', action: t('evaluate_market_makers'), busy: t('evaluating_market_makers'),
    lede: t('reference_quoting_policies_on_the_market'),
    path: '/api/mm-eval', exports: [],
    defaults: () => ({ episodes: 5, seed: 0, episode_s: 60 }), presets: () => ({ [t('default_2')]: { episodes: 5, seed: 0, episode_s: 60 } }),
    form: (F) => [group(t('evaluation'), [
      F.input(t('episodes_2'), 'episodes', { kind: 'int', min: 1, max: lim.mm_max_episodes }),
      F.input(t('first_seed'), 'seed', { kind: 'int', min: 0 }),
      F.input(t('episode_length'), 'episode_s', { kind: 'num', min: 1, max: lim.mm_max_episode_s, unit: 's', wide: true })])],
    describe: (c) => ({ title: t('compare_reference_market_makers'), items: [
      t('runs_tight_symmetric_quotes_wide_symmetric', { v0: plural(c.episodes || 0, 'noun_episode_episodes') }),
      t('each_episode_lasts_s_of_market_time', { v0: fmtVal(c.episode_s || 0), v1: fmtVal(c.seed ?? 0), v2: fmtVal((c.seed || 0) + (c.episodes || 1) - 1) }),
      t('reports_mean_reward_p_l_inventory_and')] }),
    render: mmResult,
    headline: (r) => { const b = Object.entries(r.policies).sort((a, c) => c[1].mean_reward - a[1].mean_reward)[0]; return t('best_2', { v0: policyLabel(b[0]), v1: fmtNum(b[1].mean_reward, MM_DIGITS.mean_reward) }); },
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
  const st = (S.pages.data ??= { preview: null, market: '' });
  let inspected = null;
  const tableBox = h('div'), previewBox = h('div', { class: 'data-block' }), inspectBox = h('div', { class: 'data-block' });
  const stage = makeStage();
  const nameIn = h('input', { id: 'up-name', type: 'text', placeholder: 'bars.csv', spellcheck: 'false', autocomplete: 'off' });
  const replace = h('input', { type: 'checkbox' });
  const fileIn = h('input', { type: 'file', accept: '.csv,text/csv', class: 'sr-only', tabindex: '-1', 'aria-hidden': 'true' });
  const pick = h('button', { class: 'btn', type: 'button', onclick: () => fileIn.click() }, t('choose_file'));
  const picked = h('span', { class: 'picked', text: t('no_file_chosen_you_can_also_drop') });
  const up = h('button', { class: 'btn btn-primary', type: 'button', disabled: true }, t('upload_file'));
  const upMsg = h('div', { role: 'status' });
  const wsLabel = h('span', { class: 'aside mono', title: '' });
  let pending = null;
  const setFile = (f) => {
    pending = f;
    up.disabled = !f;
    picked.textContent = f ? `${f.name}, ${fmtBytes(f.size)}` : t('no_file_chosen_you_can_also_drop');
    if (f) nameIn.value = safeName(f.name);
    upMsg.replaceChildren();
  };
  fileIn.onchange = () => setFile(fileIn.files[0] || null);
  async function upload() {
    if (!pending) return;
    if (pending.size > S.catalog.limits.csv_bytes) { upMsg.replaceChildren(h('div', { class: 'field' }, h('div', { class: 'err' }, icon('alert'), h('span', { text: t('is_the_limit_is_20_mb_split', { name: pending.name, v0: fmtBytes(pending.size) }) })))); return; }
    const name = safeName(nameIn.value || pending.name);
    up.disabled = true;
    up.setAttribute('aria-busy', 'true'); up.replaceChildren(h('span', { class: 'spin' }), t('upload_file'));
    try {
      const text = await pending.text();
      const info = await apiJson(`/api/data?name=${encodeURIComponent(name)}${replace.checked ? '&replace=1' : ''}`, { method: 'POST', type: 'text/csv', body: text });
      upMsg.replaceChildren(h('span', { class: 'run-state ok' }, icon('check'), t('added', { name: info.name, v0: plural(info.rows, 'noun_bar_bars'), v1: plural(info.symbols.length, 'noun_symbol_symbols') })));
      announce(t('upload_complete'));
      fileIn.value = ''; pending = null; picked.textContent = t('no_file_chosen_you_can_also_drop');
      await load();
      preview(info.name);
    } catch (err) {
      upMsg.replaceChildren(h('div', { class: 'field' }, h('div', { class: 'err' }, icon('alert'), h('span', { text: err.message }))));
    } finally { up.removeAttribute('aria-busy'); up.replaceChildren(t('upload_file')); up.disabled = !pending; }
  }
  up.onclick = upload;
  const drop = h('section', { class: 'upload', 'aria-label': t('add_a_csv_file') },
    h('h2', { text: t('add_bars') }),
    h('p', {}, rich('columns_symbol_timestamp_open_high_low_close', { stamp: h('span', { class: 'mono stamp', text: '2024-01-02T15:00:00+07:00' }) })),
    h('div', { class: 'row pick' }, pick, picked, fileIn),
    h('div', { class: 'row' },
      h('div', { class: 'field' }, h('label', { class: 'lab', for: 'up-name', text: t('save_as') }), nameIn),
      h('label', { class: 'field check' }, replace, h('span', { class: 'lab', text: t('replace_a_file_with_the_same_name') })), up),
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
  /** The quality report of one file, dated on the chosen venue's calendar (none: UTC dates). */
  async function inspect(name, reveal = true) {
    inspected = name;
    inspectBox.replaceChildren(h('div', { class: 'run-bar' }, h('span', { class: 'run-state', role: 'status' }, h('span', { class: 'spin' }), t('inspecting', { name }))), stage.root);
    stage.skeleton();
    if (reveal) inspectBox.scrollIntoView({ block: 'start' });
    try {
      const r = await apiJson(`/api/data/${encodeURIComponent(name)}/inspect`, { method: 'POST', body: st.market ? { market: st.market } : {} });
      inspectBox.querySelector('.run-bar').remove();
      stage.show(r.payload);
      announce(t('inspection_finished'));
    } catch (err) {
      inspectBox.querySelector('.run-bar').remove();
      stage.put(h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), t('could_not_be_inspected', { name })), h('p', { text: err.message })));
    }
  }
  function renderPreview() {
    const p = st.preview;
    if (!p) { previewBox.replaceChildren(); return; }
    put(previewBox, h('h2', { class: 'section-title', text: t('first_rows_of', { name: p.name }) }),
      p.error ? h('p', { class: 'note-block', style: 'margin-bottom: var(--sp-3)' }, h('b', { text: t('note') }), p.error) : null,
      scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
        h('thead', {}, h('tr', {}, p.header.map((c, i) => h('th', { class: i >= 2 ? 'n' : '', text: c })))),
        h('tbody', {}, p.preview.map((r) => h('tr', {}, r.map((c, i) => h('td', { class: i >= 2 ? 'n' : i === 1 ? 'num' : '', text: c }))))))));
  }
  function renderTable() {
    wsLabel.textContent = S.workspace || '';
    wsLabel.title = S.workspace || '';
    if (!S.files.length) {
      tableBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: t('the_workspace_has_no_csv_files_yet') }),
        h('p', {}, t('add_a_bar_file_above_or_start'), h('span', { class: 'mono', text: '--workspace DIR' }), t('to_use_a_folder_that_already_has'))));
      return;
    }
    tableBox.replaceChildren(scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, [[t('file')], [t('size'), 'n'], [t('symbols_2')], [t('rows'), 'n'], [t('from_3')], [t('to_2')]].map(([t, cls]) => h('th', { class: cls || null, text: t })), actsHead())),
      h('tbody', {}, S.files.map((f) => h('tr', {},
        h('td', { class: 'file', text: f.name }), h('td', { class: 'n', text: fmtBytes(f.size) }),
        f.error
          ? h('td', { class: 'wrap', colspan: 4 }, h('span', { class: 'why' }, icon('alert'), h('span', { text: t('not_a_bar_file', { v0: f.error.replace(/^csv /, '') }) })))
          : [h('td', { class: 'wrap', text: f.symbols.length > 4 ? f.symbols.slice(0, 4).join(', ') + t('and_more', { v0: f.symbols.length - 4 }) : f.symbols.join(', ') }),
            h('td', { class: 'n', text: fmtInt(f.rows) }),
            h('td', { class: 'num', text: (f.start || '').slice(0, 10) }), h('td', { class: 'num', text: (f.end || '').slice(0, 10) })],
        h('td', { class: 'acts' },
          h('button', { class: 'btn btn-small', type: 'button', onclick: () => preview(f.name) }, t('preview')),
          f.error ? null : h('button', { class: 'btn btn-small', type: 'button', onclick: () => inspect(f.name) }, t('inspect')),
          f.error ? null : h('button', { class: 'btn btn-small', type: 'button', onclick: () => go('backtest', { config: { ...DEFAULT_BACKTEST(), title: t('backtest_on', { name: f.name }), data: { csv: f.name }, benchmark: undefined } }) }, t('backtest_2')))))))));
  }
  async function load() {
    try { await refreshFiles(); } catch (err) { tableBox.replaceChildren(h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), t('the_workspace_could_not_be_read')), h('p', { text: err.message }))); return; }
    renderTable();
  }
  // Inspect reads daily bars on this venue's calendar; changing it redoes the report on screen.
  const marketSel = h('select', { id: 'inspect-market', 'aria-describedby': 'inspect-market-h' },
    h('option', { value: '' }, t('none_utc_dates')), S.catalog.markets.map((m) => h('option', { value: m, selected: m === st.market }, m)));
  marketSel.onchange = () => { st.market = marketSel.value; if (inspected) inspect(inspected, false); };
  const marketField = h('div', { class: 'field inspect-on' }, h('label', { class: 'lab', for: 'inspect-market', text: t('trading_calendar_for_inspect') }), marketSel,
    h('span', { class: 'hint', id: 'inspect-market-h', text: t('with_a_venue_inspect_dates_each_daily_bar') }));
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: t('data') }), h('p', { class: 'lede', text: t('csv_bar_files_in_the_workspace_folder') }), wsLabel),
    drop, marketField, tableBox, previewBox, inspectBox));
  tableBox.append(h('p', { class: 'faint', text: t('reading_the_workspace') }));
  renderPreview();
  load();
  return { run: () => fileIn.click(), retheme: () => stage.retheme(), destroy() { stage.destroy(); } };
}

// ---------------------------------------------------------------- runs (home)
const START = lazy(() => ([
  { route: 'ask', title: t('ask_a_research_question'), text: t('write_a_question_in_vietnamese_or_english') },
  { route: 'backtest', title: t('backtest_a_strategy'), text: t('event_driven_bars_with_next_bar_fills_2'), demo: () => backtestDemo('trend'), demoLabel: t('run_the_trend_demo') },
  { route: 'optimize', title: t('optimize_parameters'), text: t('search_strategy_and_exit_parameters_with_grid'), demo: () => optimizeFrom(DEFAULT_BACKTEST()), demoLabel: t('optimize_the_demo_strategy') },
  { route: 'factor', title: t('test_a_factor'), text: t('write_an_expression_read_its_information'), demo: () => DEFAULT_FACTOR(), demoLabel: t('evaluate_the_demo_factor') },
  { route: 'portfolio', title: t('allocate_a_portfolio'), text: t('minimum_variance_mean_risk_risk_parity_and'), demo: () => DEFAULT_PORTFOLIO(), demoLabel: t('allocate_the_demo_portfolio') },
  { route: 'regime', title: t('study_market_regimes'), text: t('classify_direction_and_volatility_fit_hmm_or'), demo: () => demo('regime'), demoLabel: t('run_the_demo_study') },
  { route: 'rl', title: t('train_an_rl_agent'), text: t('train_on_a_simulated_market_and_test'), demo: () => demo('rl'), demoLabel: t('train_the_demo_agent') },
  { route: 'book', title: t('simulate_an_order_book'), text: t('hawkes_order_flow_price_time_priority'), demo: () => demo('book'), demoLabel: t('simulate_the_demo_book') },
  { route: 'hft', title: t('replay_a_tape'), text: t('tick_level_market_making_with_queue_position'), demo: () => DEFAULT_HFT(), demoLabel: t('run_the_tick_level_demo') },
  { route: 'live', title: t('stream_a_live_book'), text: t('the_same_simulated_book_streamed_in_real'), demoLabel: t('start_the_stream') },
  { route: 'mm', title: t('compare_market_makers'), text: t('reference_quoting_policies_evaluated_on'), demoLabel: t('run_the_comparison') },
  { route: 'data', title: t('add_your_own_bars'), text: t('upload_csv_bars_to_the_workspace_audit') },
]));
const KIND_NAMES = lazy(() => ({ ask: t('question'), backtest: t('backtest_2'), optimize: t('optimize'), factor: t('factor_lab'), portfolio: t('portfolio'), hft: t('tick_level'), book: t('order_book'), mm: t('market_making'), regime: t('regimes'), rl: t('reinforcement_learning') }));
function homePage(box) {
  const startList = h('ul', { class: 'starts' }, START.map((s) => h('li', {},
    h('a', { href: '#/' + s.route, text: s.title }), h('p', { text: s.text }),
    s.demoLabel ? h('button', { class: 'btn btn-small', type: 'button', onclick: () => go(s.route, { config: s.demo ? clone(s.demo()) : undefined, run: true }) }, s.demoLabel) : h('span'))));
  const recent = history.length
    ? scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { text: t('run') }), h('th', { text: t('kind') }), h('th', { text: t('result') }), h('th', { text: t('when') }), actsHead())),
      h('tbody', {}, history.map((e) => h('tr', {},
        h('td', { class: 'wrap', text: e.title }), h('td', { class: 'kind', text: KIND_NAMES[e.kind] || e.kind }),
        h('td', { class: 'num', text: e.headline || '' }), h('td', { class: 'num faint', text: ago(e.at) }),
        h('td', { class: 'acts' }, h('button', { class: 'btn btn-small', type: 'button', onclick: () => go(e.kind, { config: e.config, result: e.result, run: !e.result }) }, e.result ? t('open') : t('run_again'))))))))
    : h('div', { class: 'empty-state' }, h('p', { text: t('no_runs_on_this_device_yet') }), h('p', { text: t('every_run_you_start_is_listed_here') }));
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: t('runs') }), h('p', { class: 'lede', text: t('start_a_run_or_reopen_one_from') })),
    h('h2', { class: 'section-title', text: t('start_a_run') }), startList,
    h('h2', { class: 'section-title', text: t('recent_runs') }), recent,
    h('p', { class: 'fine', text: t('results_from_synthetic_or_uploaded_data_are') })));
  return { destroy() {} };
}

// ---------------------------------------------------------------- shared research helpers
const VN_SYMBOLS = ['VCB', 'BID', 'CTG', 'HPG', 'FPT', 'VNM', 'MWG', 'VIC', 'GAS', 'SSI', 'VHM', 'MSN'];
const statement = (text) => h('p', { class: 'statement', text });
const provenance = (text) => h('p', { class: 'mono faint', style: 'margin-bottom: var(--sp-4)', text });
const VERDICTS = lazy(() => ({
  significant: t('significant_even_after_deflating_for_every'),
  not_significant: t('not_significant_once_every_trial_is_counted'),
  insufficient: t('not_testable_yet_the_study_has_too'),
}));
/** How far a study's numerical verdict may be relied on; a summary without it (an older run) reads as limited. */
const ELIGIBILITY = lazy(() => ({
  blocked: t('eligibility_blocked'),
  limited: t('eligibility_limited'),
  eligible_within_record: t('eligibility_eligible_within_record'),
}));
const eligibilityText = (s) => ELIGIBILITY[s.eligibility || 'limited'] || s.eligibility;
/** The server's reasons for the eligibility, as fine print under the statement. */
function eligibilityNotes(s) {
  const text = window.VietQuantDashboard.studyReasons(s);
  return text ? [h('p', { class: 'fine', style: 'margin: 0 0 var(--sp-2)', text })] : [];
}
const msNs = { enc: (r) => Math.round(Number(r) * 1e6), dec: (v) => String(trimNum(Number(v) / 1e6)) };
const numCell = (v, d = 3) => h('td', { class: 'n', text: v == null ? t('n_a') : fmtNum(v, d) });

/** Synthetic VN-like names or a workspace CSV, written to `data`. */
function universeFields(F, c, rerender, { bars = [60, 5000], defaults }) {
  const isCsv = c.data && c.data.csv !== undefined;
  if (isCsv && !c.data.csv) { const first = S.files.find((f) => !f.error); if (first) c.data.csv = first.name; }
  const out = [F.seg(t('universe'), [
    [t('synthetic'), !isCsv, () => { if (isCsv) { c.data = clone(defaults); rerender(); F.changed(); } }],
    [t('workspace_csv'), isCsv, () => { if (!isCsv) { const f = S.files.find((x) => !x.error); c.data = { csv: f ? f.name : '' }; rerender(); F.changed(); } }],
  ])];
  if (isCsv) {
    const names = S.files.filter((f) => !f.error).map((f) => f.name);
    if (c.data.csv && !names.includes(c.data.csv)) names.push(c.data.csv);
    const f = fileInfo(c.data.csv);
    out.push(names.length
      ? F.select(t('file'), 'data.csv', names.map((n) => [n, n]), { wide: true, hint: f && !f.error ? t('to', { v0: plural(f.symbols.length, 'noun_symbol_symbols'), v1: plural(f.rows, 'noun_row_rows'), v2: (f.start || '').slice(0, 10), v3: (f.end || '').slice(0, 10) }) : null, onSet: () => { rerender(); F.changed(); } })
      : prose(t('the_workspace_has_no_csv_bars_yet'), h('a', { href: '#/data', text: t('add_a_file_on_the_data_page') }), '.'));
  } else {
    out.push(
      F.input(t('symbols_2'), 'data.synthetic.symbols', { kind: 'list', wide: true, hint: t('comma_separated_synthetic_prices_share_market') }),
      F.input(t('bars_2'), 'data.synthetic.periods', { kind: 'int', min: bars[0], max: bars[1], unit: t('days') }),
      F.input(t('seed'), 'data.synthetic.seed', { kind: 'int', min: 0 }));
  }
  return out;
}
function dataText(d) {
  if (d && d.csv !== undefined) {
    const f = fileInfo(d.csv);
    return d.csv ? (f && !f.error ? `${d.csv} (${plural(f.symbols.length, 'noun_symbol_symbols')}, ${plural(f.rows, 'noun_row_rows')})` : d.csv) : t('a_workspace_csv_file');
  }
  const s = (d && d.synthetic) || {};
  return t('seed_3', { v0: plural((s.symbols || []).length, 'noun_synthetic_symbol_synthetic_symbols'), v1: plural(s.periods || 0, 'noun_daily_bar_daily_bars'), v2: seedText(s.seed) });
}
/** A data seed for the plan: the configured one, never a made-up default (the run needs one). */
const seedText = (seed) => (seed == null || seed === '' ? t('not_set') : fmtVal(seed));

// ---------------------------------------------------------------- optimize page
const OPT_EXITS = lazy(() => ({
  'exits.stop_loss_pct': [t('stop_loss'), 'float', 0.02, 0.1],
  'exits.take_profit_pct': [t('take_profit'), 'float', 0.03, 0.2],
  'exits.trailing_pct': [t('trailing_stop'), 'float', 0.02, 0.1],
  'exits.trailing_activation_pct': [t('trailing_starts_after_a_gain_of'), 'float', 0.01, 0.05],
  'exits.breakeven_after_pct': [t('break_even_after_a_gain_of'), 'float', 0.01, 0.05],
  'exits.time_stop_bars': [t('time_stop'), 'int', 5, 60],
}));
const OBJECTIVE_NAMES = lazy(() => ({
  sharpe: t('sharpe_ratio'), sortino: t('sortino_ratio'), calmar: t('calmar_ratio'), cagr: t('cagr'), total_return: t('total_return'), max_drawdown: t('max_drawdown_shallower_is_better'),
  volatility: t('volatility_lower_is_better'), profit_factor: t('profit_factor'), win_rate: t('win_rate'), expectancy: t('expectancy_per_trade'),
  only_profit: t('loss_total_profit_only'), max_drawdown_relative: t('loss_return_over_drawdown'), profit_drawdown: t('loss_profit_minus_drawdown'),
  multi_metric: t('loss_sharpe_minus_twice_the_drawdown'), trade_count_normalised: t('loss_sharpe_scaled_by_trade_count'),
}));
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
  return { title: t('optimize_2', { v0: stratLabel(config.strategy.name) }), config, ...defaultSpace(config), sampler: 'tpe', trials: 40, workers: 1, seed: 0, objective: 'sharpe', walk: null, study: '' };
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
  if (d.type === 'categorical') return t('from_2', { v0: optLabel(d.param), v1: (d.choices || []).join(', ') });
  return t('to_3', { v0: optLabel(d.param), v1: fmtVal(d.low), v2: fmtVal(d.high), v3: d.step ? t('in_steps_of', { v0: fmtVal(d.step) }) : '', v4: d.log ? t('on_a_log_scale') : '' });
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
    F.select(t('strategy'), 'config.strategy.name', strategies.map((s) => [s, stratLabel(s)]), {
      wide: true,
      onSet: (v) => { c.config.strategy = { name: v, params: clone(STRATEGY_STARTERS[v] || cat.strategies[v].params) }; Object.assign(c, defaultSpace(c.config)); rerender(); F.changed(); },
    }),
    ...bt.slice(0, 3).map((t) => prose(t)),
    h('div', { class: 'field wide' }, h('div', {}, h('button', { class: 'btn btn-small', type: 'button', onclick: () => go('backtest', { config: clone(c.config) }) }, t('edit_in_backtest')))),
    prose(t('the_data_account_costs_and_execution_settings')),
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
      ? [F.input(t('choices'), `${base}.choices`, { kind: 'text', wide: true, hint: t('comma_separated_values_to_try'), enc: (r) => listEnc(r).map(numOrText), dec: (v) => v.join(', ') })]
      : [F.input(t('lowest'), `${base}.low`, { kind: num, unit: d.param.endsWith('_pct') ? t('fraction') : null }), F.input(t('highest'), `${base}.high`, { kind: num, unit: d.param.endsWith('_pct') ? t('fraction') : null }),
        F.input(t('step'), `${base}.step`, { kind: num, min: d.type === 'int' ? 1 : 0, optional: true, placeholder: t('any'), hint: t('optional_the_grid_sampler_needs_a_step') }),
        F.bool(t('spread_draws_evenly_on_a_log_scale'), `${base}.log`, { wide: false })];
    rows.push(h('div', { class: 'sub' },
      h('div', { class: 'sub-head' }, h('b', { text: optLabel(d.param) }), h('span', { class: 'faint mono', text: d.param }),
        h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => { c.space.splice(i, 1); setPair(); rerender(); F.changed(); } }, t('remove'))),
      F.seg(t('search_as'), [[t('whole_numbers'), d.type === 'int', () => setType('int')], [t('decimals'), d.type === 'float', () => setType('float')], [t('choices'), d.type === 'categorical', () => setType('categorical')]]),
      ...fields));
  });
  const used = new Set(c.space.map((d) => d.param));
  const addable = [...searchable(c.config), ...Object.keys(OPT_EXITS)].filter((n) => !used.has(n));
  const adderId = 'add-param';
  const adder = h('select', { id: adderId }, h('option', { value: '' }, t('choose_a_parameter')), addable.map((n) => h('option', { value: n }, `${optLabel(n)}${n.includes('.') ? t('exit') : ''}`)));
  adder.onchange = () => { if (adder.value) { c.space.push(newDim(adder.value, c.config)); rerender(); F.changed(); } };
  const numeric = c.space.filter((d) => d.type !== 'categorical').map((d) => [d.param, optLabel(d.param)]);
  const space = [
    ...rows,
    h('div', { class: 'field wide' }, h('label', { class: 'lab', for: adderId, text: t('add_a_parameter_to_search') }), adder,
      h('span', { class: 'hint', text: t('strategy_parameters_and_the_exit_rules') })),
  ];
  if (!c.space.length) space.unshift(prose(t('nothing_to_search_yet_add_at_least')));
  if (numeric.length > 1) {
    space.push(F.checkbox(t('keep_one_parameter_below_another'), !!c.pair, (on) => { c.pair = on ? { a: numeric[0][0], b: numeric[1][0] } : null; rerender(); }, { hint: t('skips_combinations_such_as_a_fast_window') }));
    if (c.pair) space.push(F.select(t('lower_parameter'), 'pair.a', numeric, { wide: false }), F.select(t('higher_parameter'), 'pair.b', numeric, { wide: false }));
  }

  const chosen = opt.samplers.find((s) => s.name === c.sampler);
  const objectives = [...opt.metrics, ...opt.losses];
  if (!objectives.includes(c.objective)) objectives.push(c.objective);
  const search = [
    F.select(t('sampler'), 'sampler', opt.samplers.map((s) => [s.name, samplerLabel(s.name)]), { wide: true, hint: chosen ? tk('sampler', chosen.name, chosen.summary) : null, onSet: () => rerender() }),
    F.input(t('trials'), 'trials', { kind: 'int', min: 1, max: lim.opt_max_trials, hint: t('backtests_to_run_at_most_in_the', { v0: fmtInt(lim.opt_max_trials) }) }),
    F.input(t('parallel_workers'), 'workers', { kind: 'int', min: 1, max: lim.opt_max_workers, hint: t('separate_processes_the_result_is_the_same') }),
    F.select(t('objective'), 'objective', objectives.map((n) => [n, objectiveLabel(n)]), { wide: true, hint: t('higher_is_better_metrics_where_lower_is') }),
    F.input(t('minimum_trades'), 'min_trades', { kind: 'int', min: 1, optional: true, placeholder: t('no_minimum'), hint: t('parameter_sets_with_fewer_trades_are') }),
    F.input(t('seed'), 'seed', { kind: 'int', min: 0 }),
  ];

  const walkOn = !!c.walk;
  const walk = [F.checkbox(t('walk_forward'), walkOn, (on) => { c.walk = on ? { train: 252, test: 63, step: 63, anchored: false, purge: 0, embargo: 0 } : null; rerender(); },
    { hint: t('searches_each_train_window_then_scores_the') })];
  if (walkOn) walk.push(
    F.input(t('train_window'), 'walk.train', { kind: 'int', min: 2, unit: t('bars') }), F.input(t('test_window'), 'walk.test', { kind: 'int', min: 1, unit: t('bars') }),
    F.input(t('step'), 'walk.step', { kind: 'int', min: 1, unit: t('bars') }),
    F.bool(t('expanding_train_window'), 'walk.anchored', { hint: t('the_train_window_starts_at_the_first'), wide: false }),
    F.input(t('purge'), 'walk.purge', { kind: 'int', min: 0, unit: t('bars'), optional: true, def: 0, hint: t('bars_dropped_from_the_end_of_each') }),
    F.input(t('embargo'), 'walk.embargo', { kind: 'int', min: 0, unit: t('bars'), optional: true, def: 0, hint: t('bars_left_between_train_and_test') }));

  const studyOn = !!c.study;
  const study = [F.checkbox(t('count_every_trial_in_a_study'), studyOn, (on) => { c.study = on ? 'app-optimize' : ''; rerender(); },
    { hint: t('the_study_keeps_every_trial_in_the') })];
  if (studyOn) study.push(F.input(t('study_name'), 'study', { wide: true, hint: t('letters_digits_spaces_dots_dashes_and') }));

  return [
    group(t('run'), [F.input(t('title'), 'title', { wide: true })]),
    group(t('backtest_to_optimise'), back),
    group(t('search_space'), space),
    group(t('search'), search),
    group(t('walk_forward_validation'), walk, { collapsible: true, open: walkOn, summary: walkOn ? t('on') : t('off') }),
    group(t('study'), study, { collapsible: true, open: studyOn, summary: studyOn ? t('on') : t('off') }),
  ];
}
const SAMPLER_NAMES = lazy(() => ({ grid: t('grid'), random: t('random'), lhs: t('latin_hypercube'), tpe: t('tpe_parzen_estimators'), gp: t('gaussian_process'), hyperband: t('hyperband'), genetic: t('genetic'), cmaes: t('cma_es'), halving: t('successive_halving') }));
const samplerLabel = (n) => SAMPLER_NAMES[n] || humanize(n);
function describeOptimize(c) {
  const lim = S.catalog.limits, items = [];
  const space = c.space || [];
  items.push(space.length ? t('searches', { v0: space.map(dimText).join('; ') }) : t('nothing_to_search_yet_add_a_parameter'));
  if (c.pair) items.push(t('combinations_where_is_not_below_are_skipped', { v0: optLabel(c.pair.a).toLowerCase(), v1: optLabel(c.pair.b).toLowerCase() }));
  const s = S.catalog.optimize.samplers.find((x) => x.name === c.sampler);
  const sizes = space.map(dimLevels);
  const grid = sizes.every((x) => x != null) && space.length ? sizes.reduce((a, b) => a * b, 1) : null;
  items.push(t('sampler_2', { v0: samplerLabel(c.sampler), v1: s ? tk('sampler', s.name, s.summary) : '', v2: c.sampler === 'grid' && grid ? t('this_grid_has_combinations', { v0: fmtInt(grid), v1: grid > c.trials ? t('more_than_the_trials_so_only_part', { v0: fmtInt(c.trials) }) : '' }) : '' }));
  items.push(t('runs_up_to_on_maximising_seed', { v0: plural(c.trials || 0, 'noun_trial_trials'), v1: plural(c.workers || 1, 'noun_worker_workers'), v2: objectiveLabel(c.objective).toLowerCase(), v3: c.min_trades ? t('discarding_sets_with_fewer_than', { v0: plural(c.min_trades, 'noun_trade_trades') }) : '', v4: fmtVal(c.seed ?? 0) }));
  if (c.walk) {
    const span = regimeSpan(c.config);
    const w = c.walk, folds = span ? Math.floor((span.bars - w.train - (w.embargo || 0) - w.test) / w.step) + 1 : null;
    items.push(t('walk_forward_searches_of_training_then_tests', { v0: plural(w.train, 'noun_bar_bars'), v1: plural(w.test, 'noun_bar_bars'), v2: plural(w.step, 'noun_bar_bars'), v3: w.anchored ? t('with_a_growing_train_window') : '', v4: w.purge ? t('purging', { purge: w.purge }) : '', v5: w.embargo ? t('with_a_bar_embargo', { embargo: w.embargo }) : '' }));
    if (folds != null && folds > 0) items.push(t('that_is_about_and_backtests', { v0: plural(folds, 'noun_fold_folds'), v1: fmtInt(folds * (c.trials || 0)), v2: folds * (c.trials || 0) > lim.opt_max_work ? t('above_the_app_s_limit_of_lower', { v0: fmtInt(lim.opt_max_work) }) : '' }));
  }
  items.push(c.study ? t('every_trial_is_recorded_in_the_study', { study: c.study }) : t('no_study_the_trials_are_not_recorded'));
  items.push(t('stops_after_seconds_even_if_trials_remain', { v0: fmtInt(lim.opt_max_seconds) }));
  return { title: t('optimize_parameters_2', { v0: stratLabel(getPath(c, 'config.strategy.name')) }), items, after: t('the_best_parameters_are_a_statement_about') };
}
/** The dashboard carries the run statement; this adds what only the study knows. */
function optimizeLead(r) {
  const s = r.summary, out = [];
  if (s.study) {
    const dsr = s.study.deflated_sharpe;
    out.push(h('p', { class: 'prose', style: 'margin-bottom: var(--sp-3)', text: t('study_now_counts_the_best_result_is', { name: s.study.name, v0: plural(s.study.n_trials, 'noun_trial_trials'), v1: dsr != null ? t('the_deflated_sharpe_ratio_is', { v0: fmtNum(dsr, 2) }) : '', v2: VERDICTS[s.study.verdict] || s.study.verdict, v3: eligibilityText(s.study) }) }),
      ...eligibilityNotes(s.study));
  }
  if (s.timed_out) out.push(h('p', { class: 'prose', style: 'margin-bottom: var(--sp-3)', text: t('the_second_limit_stopped_the_search_early', { v0: fmtInt(S.catalog.limits.opt_max_seconds) }) }));
  return out;
}
const optimizePage = (box, intent) => configPage(box, intent, {
  key: 'optimize', title: t('optimize'), noun: 'optimization', action: t('run_optimization'), busy: t('running_optimization'),
  lede: t('search_strategy_and_exit_parameters_with_a'),
  path: '/api/optimize', body: optimizeBody, exports: [{ label: t('download_report'), path: '/api/optimize/html', suffix: '' }],
  defaults: () => optimizeFrom((S.pages.backtest && S.pages.backtest.cfg) || DEFAULT_BACKTEST()),
  presets: () => ({
    [t('current_backtest_settings')]: optimizeFrom((S.pages.backtest && S.pages.backtest.cfg) || DEFAULT_BACKTEST()),
    [t('sma_crossover_demo')]: optimizeFrom(DEFAULT_BACKTEST()),
    [t('sma_crossover_with_exits')]: { ...optimizeFrom({ ...DEFAULT_BACKTEST(), exits: { stop_loss_pct: 0.05 } }), title: t('optimize_sma_crossover_and_its_stop_loss'), space: [newDim('fast', DEFAULT_BACKTEST()), newDim('slow', DEFAULT_BACKTEST()), newDim('exits.stop_loss_pct', DEFAULT_BACKTEST())], pair: { a: 'fast', b: 'slow' } },
    [t('walk_forward_demo')]: { ...optimizeFrom(DEFAULT_BACKTEST()), title: t('walk_forward_sma_crossover'), trials: 12, walk: { train: 504, test: 126, step: 126, anchored: false, purge: 0, embargo: 0 } },
  }),
  form: optimizeForm, describe: describeOptimize, lead: optimizeLead,
  actions: (r) => [
    h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => go('backtest', { config: { ...clone(r.summary.best_config), title: t('parameters', { v0: r.summary.walk_forward ? t('latest_fold') : t('best_3') }) } }) }, r.summary.walk_forward ? t('open_latest_fold_in_backtest') : t('open_best_in_backtest')),
    h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => download(new Blob([JSON.stringify(r.summary.best_config, null, 2)], { type: 'application/json' }), 'vietquant-best-config.json') }, t('download_best_configuration')),
  ],
  headline: (r) => (r.summary.walk_forward ? t('out_of_sample_sharpe', { v0: fmtNum(r.summary.oos_sharpe, 2), v1: plural(r.summary.folds, 'noun_fold_folds') }) : t('best_4', { objective: r.summary.objective, v0: fmtNum(r.summary.best_score, 2), v1: plural(r.summary.n_trials, 'noun_trial_trials') })),
});

// ---------------------------------------------------------------- factor lab page
const DEFAULT_FACTOR = () => ({
  title: t('momentum_to_volatility_factor'), mode: 'eval',
  expression: 'CSRank(Mean($close, 5) / Mean($close, 20) - 1)', label: '',
  data: { synthetic: { symbols: VN_SYMBOLS.slice(), periods: 750, seed: 5 } },
  quantiles: 5, horizons: [1, 5, 21],
  study: 'factor-mining', proposer: 'grammar_random', seed: 0, rounds: 10, batch: 8, depth: 3, metric: 'rank_ic', horizon: 1, min_names: 5, top: 10,
});
const METRIC_NAMES = lazy(() => ({ rank_ic: t('rank_ic'), ic_ir: t('ic_information_ratio'), sharpe: t('long_short_sharpe') }));
const PROPOSER_NAMES = lazy(() => ({ grammar_random: t('random_from_the_grammar'), mutate: t('mutate_the_best_so_far') }));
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
    return r.ok ? { note: t('valid_reads', { v0: r.lookahead ? t('looks_ahead', { v0: plural(r.lookahead, 'noun_bar_bars') }) : r.lookback == null ? t('uses_all_earlier_bars') : t('needs_of_history', { v0: plural(r.lookback, 'noun_bar_bars') }), v1: r.fields.map((f) => '$' + f).join(', ') || t('no_fields') }) } : { message: r.message };
  };
  const modes = F.seg(t('mode'), [
    [t('evaluate_an_expression'), !mine, () => { c.mode = 'eval'; rerender(); F.changed(); }],
    [t('mine_expressions'), mine, () => { c.mode = 'mine'; rerender(); F.changed(); }],
  ]);
  const groups = F.input(t('groups'), 'groups', {
    kind: 'text', optional: true, wide: true, placeholder: 'VCB:bank, BID:bank, HPG:steel',
    hint: t('optional_symbol_group_pairs_for_ic_by'),
    enc: parseGroups, dec: (g) => Object.entries(g).map(([k, v]) => `${k}:${v}`).join(', '),
    valid: (raw) => (parseGroups(raw) ? null : t('write_pairs_such_as_vcb_bank_separated')),
  });
  const universe = group(t('universe'), universeFields(F, c, rerender, { bars: [120, 5000], defaults: DEFAULT_FACTOR().data }));
  if (!mine) {
    return [
      group(t('run'), [F.input(t('title'), 'title', { wide: true }), modes]),
      group(t('expression'), [
        F.area(t('expression'), 'expression', { rows: 3, remote: check(false), hint: t('qlib_style_for_example_mean_close_5') }),
        F.area(t('label_expression'), 'label', { rows: 2, optional: true, remote: check(true), hint: t('what_the_factor_should_predict_empty_uses') }),
      ]),
      universe,
      group(t('evaluation'), [
        F.input(t('quantiles'), 'quantiles', { kind: 'int', min: 2, max: 10, hint: t('needs_at_least_this_many_symbols') }),
        F.input(t('periods'), 'horizons', { kind: 'text', unit: t('bars'), hint: t('forward_return_horizons_comma_separated_up_to'), enc: (r) => listEnc(r).map(Number), dec: (v) => v.join(', '), valid: (raw) => (listEnc(raw).length <= 5 && listEnc(raw).every((x) => /^\d+$/.test(x) && Number(x) >= 1 && Number(x) <= 252) ? null : t('enter_whole_numbers_from_1_to_252')) }),
        groups,
      ]),
    ];
  }
  const prop = cat.proposers.find((p) => p.name === c.proposer), met = cat.metrics.find((m) => m.name === c.metric);
  return [
    group(t('run'), [F.input(t('title'), 'title', { wide: true }), modes]),
    universe,
    group(t('search'), [
      F.input(t('study'), 'study', { wide: true, hint: t('counts_every_expression_tried_so_the_verdict') }),
      F.select(t('proposer'), 'proposer', cat.proposers.map((p) => [p.name, PROPOSER_NAMES[p.name] || humanize(p.name)]), { wide: true, hint: prop ? tk('proposer', prop.name, prop.summary) : null }),
      F.select(t('score_by'), 'metric', cat.metrics.map((m) => [m.name, METRIC_NAMES[m.name] || humanize(m.name)]), { wide: true, hint: met ? tk('factor_metric', met.name, met.summary) : null }),
      F.input(t('rounds'), 'rounds', { kind: 'int', min: 1, max: lim.factor_max_candidates }), F.input(t('proposals_per_round'), 'batch', { kind: 'int', min: 1, max: 16 }),
      F.input(t('expression_depth'), 'depth', { kind: 'int', min: 1, max: 4, hint: t('deeper_expressions_combine_more_operators') }),
      F.input(t('forward_return'), 'horizon', { kind: 'int', min: 1, max: 60, unit: t('bars') }),
      F.input(t('minimum_symbols_per_date'), 'min_names', { kind: 'int', min: 3, max: 64 }), F.input(t('leaderboard_size'), 'top', { kind: 'int', min: 1, max: 25 }),
      F.input(t('holdout'), 'holdout', { kind: 'num', min: 0.05, max: 0.5, optional: true, placeholder: t('none'), hint: t('share_of_the_last_bars_kept_out') }),
      F.input(t('seed'), 'seed', { kind: 'int', min: 0 }),
    ]),
    group(t('groups'), [groups], { collapsible: true, open: !!c.groups, summary: c.groups ? t('on') : t('off') }),
  ];
}
function describeFactor(c) {
  const lim = S.catalog.limits;
  if (c.mode === 'mine') {
    const n = (c.rounds || 0) * (c.batch || 0);
    const items = [
      t('data_3', { v0: dataText(c.data) }),
      t('proposes_per_round_for_about_in_all', { v0: PROPOSER_NAMES[c.proposer] || c.proposer, v1: plural(c.batch || 0, 'noun_expression_expressions'), v2: plural(c.rounds || 0, 'noun_round_rounds'), v3: fmtInt(n), v4: n > lim.factor_max_candidates ? t('above_the_app_s_limit_of', { v0: fmtInt(lim.factor_max_candidates) }) : '' }),
      t('each_is_scored_by_against_the_next', { v0: (METRIC_NAMES[c.metric] || c.metric).toLowerCase(), v1: plural(c.horizon || 1, 'noun_bar_bars'), v2: c.min_names || 5, v3: c.holdout ? t('the_last_of_bars_is_held_out', { v0: fmtPct(c.holdout, 0) }) : '' }),
      t('every_valid_new_expression_is_recorded_in', { v0: c.study || '' }),
    ];
    return { title: t('mine_factor_expressions'), items, after: t('the_best_of_many_random_expressions_looks') };
  }
  const items = [t('data_3', { v0: dataText(c.data) }), t('expression_2', { v0: c.expression || t('none_yet') }),
    c.label ? t('predicts_the_label', { label: c.label }) : t('predicts_the_forward_return_over', { v0: (c.horizons || []).join(', '), v1: (c.horizons || []).length === 1 && c.horizons[0] === 1 ? t('bar') : t('bars') }),
    t('sorts_symbols_into_each_date_and_reports', { v0: plural(c.quantiles || 0, 'noun_quantile_quantiles'), v1: c.groups ? t('adds_ic_by_group') : '' })];
  return { title: t('evaluate_a_factor'), items };
}
function factorLead(r, cfg) {
  const s = r.summary;
  if (cfg.mode !== 'mine') return [];
  const rows = r.leaderboard, holdout = rows.some((x) => x.holdout_ic != null);
  const best = rows[0];
  const dsr = s.deflated_sharpe;
  const out = [
    statement(best
      ? t('scored_the_best_has_study_now_counts', { v0: plural(s.n_recorded, 'noun_new_expression_new_expressions'), expr: best.expr, v1: (METRIC_NAMES[s.metric] || s.metric).toLowerCase(), v2: fmtNum(best.score, 3), study: s.study, v3: plural(s.n_trials, 'noun_trial_trials'), v4: VERDICTS[s.verdict] || s.verdict, v5: dsr != null ? t('deflated_sharpe', { v0: fmtNum(dsr, 2) }) : '', v6: eligibilityText(s) })
      : t('no_expression_scored_could_not_be_evaluated', { v0: plural(s.n_invalid, 'noun_proposal_proposals') })),
    ...(best ? eligibilityNotes(s) : []),
    h('p', { class: 'fine', style: 'margin-top: 0', text: t('a_leaderboard_of_random_expressions_always') }),
    provenance(t('seed_recorded_repeats_invalid', { proposer: s.proposer, v0: fmtVal(cfg.seed ?? 0), v1: plural(s.rounds, 'noun_round_rounds'), v2: fmtInt(s.n_recorded), v3: fmtInt(s.n_duplicates), v4: fmtInt(s.n_invalid) })),
  ];
  for (const note of s.notes || []) out.push(h('p', { class: 'fine', style: 'margin: 0 0 var(--sp-2)', text: note }));
  if (rows.length) {
    out.push(h('h2', { class: 'section-title', text: t('leaderboard') }), scrollBox({ class: 'tbl-wrap', style: 'margin-bottom: var(--sp-5)' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { class: 'n', text: t('rank') }), h('th', { text: t('expression') }), [t('score'), t('mean_ic'), t('ic_ratio'), t('sharpe'), t('deflated_sharpe_2')].map((t) => h('th', { class: 'n', text: t })), holdout ? h('th', { class: 'n', text: t('holdout_ic') }) : null, actsHead())),
      h('tbody', {}, rows.map((x) => h('tr', {}, h('td', { class: 'n', text: fmtInt(x.rank) }), h('td', { class: 'wrap mono', text: x.expr }),
        numCell(x.score), numCell(x.ic_mean), numCell(x.ic_ir, 2), numCell(x.sharpe, 2), numCell(x.dsr, 2), holdout ? numCell(x.holdout_ic) : null,
        h('td', { class: 'acts' }, h('button', { class: 'btn btn-small', type: 'button', onclick: () => go('factor', { config: { ...clone(cfg), mode: 'eval', expression: x.expr, title: t('factor', { v0: x.expr.slice(0, 40) }) } }) }, t('evaluate')))))))));
    if (r.payload) out.push(h('h2', { class: 'section-title', text: t('best_expression') }));
  }
  return out;
}
const factorPage = (box, intent) => configPage(box, intent, {
  key: 'factor', title: t('factor_lab'), lede: t('write_a_factor_expression_and_read_its'),
  noun: (c) => (c.mode === 'mine' ? t('factor_search') : t('factor_evaluation')), action: (c) => (c.mode === 'mine' ? t('mine_expressions') : t('evaluate_factor')), busy: (c) => (c.mode === 'mine' ? t('mining_expressions') : t('evaluating_factor')),
  path: (c) => (c.mode === 'mine' ? '/api/factor/mine' : '/api/factor/eval'), body: factorBody,
  exports: [{ label: t('download_report'), path: (c) => (c.mode === 'mine' ? '/api/factor/mine/html' : '/api/factor/eval/html'), suffix: '' }],
  defaults: DEFAULT_FACTOR,
  presets: () => ({
    [t('momentum_factor')]: DEFAULT_FACTOR(),
    [t('mean_reversion_factor')]: { ...DEFAULT_FACTOR(), title: t('short_term_reversal'), expression: 'CSRank(-($close / Ref($close, 5) - 1))' },
    [t('mining_demo')]: { ...DEFAULT_FACTOR(), title: t('mine_expressions'), mode: 'mine' },
  }),
  form: factorForm, describe: describeFactor, lead: factorLead,
  headline: (r) => (r.leaderboard ? t('scored', { v0: plural(r.summary.n_recorded, 'noun_expression_expressions'), v1: VERDICTS[r.summary.verdict] || r.summary.verdict, v2: eligibilityText(r.summary) }) : t('mean_ic_spread', { v0: fmtNum(r.summary.mean_ic, 3), v1: fmtPct(r.summary.spread) })),
});

// ---------------------------------------------------------------- portfolio page
const DEFAULT_PORTFOLIO = () => ({
  title: t('minimum_variance_eight_vn_names'), data: { synthetic: { symbols: VN_SYMBOLS.slice(0, 8), periods: 750, seed: 5 } },
  method: 'min_variance', measure: 'cvar', objective: 'min_risk', covariance: 'ledoit_wolf', lookback: 252,
  constraints: { max_weight: 0.3 }, allocation: { cash: '1000000000', lot_size: 100, method: 'greedy' },
});
const METHOD_NAMES = lazy(() => ({ min_variance: t('minimum_variance'), mean_risk: t('mean_risk'), risk_parity: t('risk_parity'), hrp: t('hierarchical_risk_parity'), herc: t('herc'), nco: t('nested_clustered_optimisation') }));
const MEASURE_NAMES = lazy(() => ({
  cvar: t('cvar_the_average_of_the_worst_5'), mad: t('mean_absolute_deviation'), cdar: t('cdar_the_average_of_the_deepest_drawdowns'), semi_mad: t('semi_mean_absolute_deviation'),
  variance: t('variance'), std: t('standard_deviation'), semi_variance: t('semi_variance'), worst: t('worst_day'), mdd: t('maximum_drawdown'), add: t('average_drawdown'), ulcer: t('ulcer_index'),
  gmd: t('gini_mean_difference'), evar: t('entropic_value_at_risk'), flpm: t('first_lower_partial_moment'), slpm: t('second_lower_partial_moment'),
}));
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
    F.select(t('method'), 'method', cat.methods.map((m) => [m.name, METHOD_NAMES[m.name] || humanize(m.name)]), { wide: true, hint: method ? tk('method', method.name, method.summary) : null, onSet: () => rerender() }),
  ];
  if (c.method === 'mean_risk') fields.push(
    F.select(t('risk_measure'), 'measure', cat.measures.map((m) => [m, MEASURE_NAMES[m] || humanize(m)]), { wide: true, hint: t('measured_on_the_historical_daily_returns_of') }),
    F.select(t('goal'), 'objective', [['min_risk', t('lowest_risk')], ['ratio', t('best_return_per_unit_of_risk')]], { wide: true }));
  fields.push(
    F.select(t('covariance_estimator'), 'covariance', cat.covariance.map((m) => [m, humanize(m)]), { wide: true, hint: c.method === 'mean_risk' ? t('mean_risk_weights_come_from_scenarios_the') : t('estimates_how_the_assets_move_together') }),
    F.input(t('lookback'), 'lookback', { kind: 'int', min: 30, max: lim.portfolio_max_lookback, unit: t('days'), hint: t('most_recent_daily_returns_used') }),
    F.input(t('periods_per_year'), 'periods_per_year', { kind: 'int', min: 1, optional: true, def: 252 }));
  const cons = [
    F.input(t('max_weight'), 'constraints.max_weight', { kind: 'num', unit: '%', min: 1, max: 100, optional: true, placeholder: t('no_limit'), enc: pctNumber.enc, dec: pctNumber.dec, hint: needsCons ? t('cap_on_any_one_asset') : t('applies_to_minimum_variance_and_mean_risk') }),
    F.input(t('max_assets'), 'constraints.max_assets', { kind: 'int', min: 1, max: lim.portfolio_max_symbols, optional: true, placeholder: t('no_limit'), hint: needsCons ? t('holds_at_most_this_many_names') : t('applies_to_minimum_variance_and_mean_risk') }),
    F.area(t('group_limits'), 'constraints.groups', {
      rows: 3, optional: true, placeholder: 'banks: VCB, BID, CTG <= 40',
      hint: t('one_group_per_line_name_a_colon'),
      enc: parseGroupLines, dec: (g) => Object.entries(g).map(([k, v]) => `${k}: ${v.symbols.join(', ')} <= ${trimNum(v.max * 100)}`).join('\n'),
      valid: (raw) => (parseGroupLines(raw) ? null : t('write_lines_such_as_banks_vcb_bid')),
    }),
  ];
  const lots = !!c.allocation;
  const alloc = [F.checkbox(t('round_to_whole_lots'), lots, (on) => { c.allocation = on ? { cash: '1000000000', lot_size: 100, method: 'greedy' } : undefined; rerender(); },
    { hint: t('turns_the_weights_into_shares_you_could') })];
  if (lots) alloc.push(
    F.input(t('cash_to_invest'), 'allocation.cash', { kind: 'dec', min: 0 }), F.input(t('lot_size'), 'allocation.lot_size', { kind: 'int', min: 1, unit: t('shares') }),
    F.select(t('rounding'), 'allocation.method', cat.allocation_methods.map((m) => [m, { greedy: t('greedy_fast_close_to_the_target'), lp: t('linear_programme_rounds_the_whole_set'), exact: t('exact_search_smallest_gap_slowest') }[m] || m]), { wide: true }));
  return [
    group(t('run'), [F.input(t('title'), 'title', { wide: true })]),
    group(t('universe'), universeFields(F, c, rerender, { bars: [120, 5000], defaults: DEFAULT_PORTFOLIO().data })),
    group(t('method'), fields),
    group(t('constraints'), cons),
    group(t('whole_lot_allocation'), alloc, { collapsible: true, open: lots, summary: lots ? t('on') : t('off') }),
  ];
}
function describePortfolio(c) {
  const mname = METHOD_NAMES[c.method] || c.method;
  const items = [t('data_the_last', { v0: dataText(c.data), v1: plural(c.lookback || 0, 'noun_daily_return_daily_returns') }),
    c.method === 'mean_risk' ? t('on_historical_scenarios', { mname, v0: c.objective === 'ratio' ? t('the_best_return_per_unit_of') : t('the_lowest'), v1: (MEASURE_NAMES[c.measure] || c.measure).toLowerCase() }) : t('with_the_covariance_estimator', { mname, v0: humanize(c.covariance).toLowerCase() })];
  const k = c.constraints || {};
  const bits = [k.max_weight && t('no_asset_above', { v0: fmtVal(trimNum(k.max_weight * 100)) }), k.max_assets && t('at_most', { v0: plural(k.max_assets, 'noun_asset_assets') }), k.groups && Object.keys(k.groups).length && `${plural(Object.keys(k.groups).length, 'noun_group_limit_group_limits')}`].filter(Boolean);
  items.push(bits.length ? t('constraints_long_only_fully_invested', { v0: bits.join(', ') }) : t('long_only_fully_invested_no_other_constraints'));
  items.push(t('compares_the_result_with_an_equal_weight'));
  if (c.allocation) items.push(t('rounds_the_weights_to_whole_lots_of', { v0: fmtInt(c.allocation.lot_size), v1: fmtNum(Number(c.allocation.cash), 0) }));
  return { title: t('allocate_with', { v0: mname.toLowerCase() }), items, after: t('weights_are_estimated_from_past_returns_they') };
}
function portfolioTrail(r) {
  const a = r.allocation;
  if (!a) return [];
  return [h('h2', { class: 'section-title', text: t('whole_lot_allocation') }),
    h('p', { class: 'prose', style: 'margin-bottom: var(--sp-3)', text: t('of_is_spent_is_left_over_and', { v0: fmtNum(Number(a.spent), 0), v1: fmtNum(Number(a.cash), 0), v2: fmtNum(Number(a.leftover), 0), v3: fmtPct(a.tracking_gap), v4: a.optimal ? '' : t('the_rounding_is_not_proven_the_closest') }) }),
    scrollBox({ class: 'tbl-wrap', style: 'margin-bottom: var(--sp-5)' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { text: t('symbol') }), [t('last_close'), t('lots'), t('shares_3'), t('value'), t('target_weight'), t('held_weight')].map((t) => h('th', { class: 'n', text: t })))),
      h('tbody', {}, a.rows.map((x) => h('tr', {}, h('td', { text: x.symbol }), numCell(x.price, 2), numCell(x.lots, 0), numCell(x.shares, 0), numCell(Number(x.notional), 0), h('td', { class: 'n', text: fmtPct(x.target_weight, 1) }), h('td', { class: 'n', text: fmtPct(x.weight, 1) }))))))];
}
const portfolioPage = (box, intent) => configPage(box, intent, {
  key: 'portfolio', title: t('portfolio'), noun: 'optimization', action: t('optimize_portfolio'), busy: t('optimizing_portfolio'),
  lede: t('allocate_across_a_universe_with_covariance'),
  path: '/api/portfolio', exports: [{ label: t('download_report'), path: '/api/portfolio/html', suffix: '' }],
  defaults: DEFAULT_PORTFOLIO,
  presets: () => ({
    [t('minimum_variance')]: DEFAULT_PORTFOLIO(),
    [t('cvar_with_a_sector_cap')]: { ...DEFAULT_PORTFOLIO(), title: t('minimum_cvar_with_a_bank_cap'), method: 'mean_risk', measure: 'cvar', constraints: { max_weight: 0.35, groups: { banks: { symbols: ['VCB', 'BID', 'CTG'], max: 0.5 } } } },
    [t('hierarchical_risk_parity')]: { ...DEFAULT_PORTFOLIO(), title: t('hierarchical_risk_parity'), method: 'hrp', constraints: {} },
  }),
  form: portfolioForm, describe: describePortfolio, trail: portfolioTrail,
  headline: (r) => t('volatility', { v0: METHOD_NAMES[r.summary.method] || r.summary.method, v1: fmtPct(r.summary.volatility) }),
});

// ---------------------------------------------------------------- tick-level page
const DEFAULT_HFT = () => ({
  title: t('market_maker_on_a_synthetic_tape'),
  data: { source: 'synthetic', seed: 7, duration_s: 60, initial_price: '100.00', depth: 10, snapshot_interval_ms: 10, feed_latency_ns: 1000000 },
  asset: { symbol: 'SIM', tick_size: '0.01', lot_size: '1' },
  strategy: { name: 'market_maker', half_spread_ticks: 2, qty_lots: 1, max_position: 5, interval_ns: 100000000, skew_ticks_per_lot: 0.5, post_only: true },
  latency: { model: 'constant', entry_ns: 1000000, response_ns: 1000000 },
  queue: 'risk_averse', queueFn: 'power', queueN: 1, exchange: 'no_partial',
  fees: { maker_bps: '-1', taker_bps: '3' }, initial_cash: '0', record_interval_ns: 1000000000,
});
const LATENCY_DEFAULTS = { constant: { entry_ns: 1000000, response_ns: 1000000 }, feed: { mul_entry: 4, mul_resp: 3, window_ns: 1000000000 }, cubic: { min_entry_ns: 500000, seed: 1 } };
const LATENCY_NAMES = lazy(() => ({ constant: t('constant'), feed: t('follows_the_feed'), cubic: t('cubic_with_jitter') }));
const QUEUE_NAMES = lazy(() => ({ risk_averse: t('risk_averse'), front: t('front'), strict: t('strict'), prob: t('probabilistic'), l3: t('level_3_fifo') }));
const EXCHANGE_NAMES = lazy(() => ({ no_partial: t('no_partial_fills'), partial: t('partial_fills'), partial_capped: t('partial_fills_capped') }));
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
  const info = (kind, list, name) => { const m = list.find((x) => x.name === name); return m ? tk(kind, m.name, m.summary) : undefined; };
  const data = [F.seg(t('tape'), [
    [t('synthetic'), !tape, () => { if (tape) { c.data = DEFAULT_HFT().data; rerender(); F.changed(); } }],
    [t('workspace_tape'), tape, () => { if (!tape) { c.data = { source: 'csv', file: S.files.length ? S.files[0].name : '' }; rerender(); F.changed(); } }],
  ])];
  if (tape) {
    data.push(S.files.length
      ? F.select(t('tape_file'), 'data.file', S.files.map((f) => [f.name, f.name]), { wide: true, hint: t('a_csv_with_columns_kind_exch_ts'), onSet: () => F.changed() })
      : prose(t('no_csv_files_are_in_the_workspace')));
  } else {
    data.push(
      F.input(t('duration'), 'data.duration_s', { kind: 'num', min: 1, max: lim.hft_max_duration_s, unit: 's' }), F.input(t('seed'), 'data.seed', { kind: 'int', min: 0 }),
      F.input(t('initial_price'), 'data.initial_price', { kind: 'dec', min: 0 }), F.input(t('depth'), 'data.depth', { kind: 'int', min: 1, max: lim.hft_max_depth, unit: t('levels') }),
      F.input(t('snapshot_every'), 'data.snapshot_interval_ms', { kind: 'int', min: lim.hft_min_snapshot_ms, max: 60000, unit: 'ms' }),
      F.input(t('feed_delay'), 'data.feed_latency_ns', { kind: 'num', min: 0, unit: 'ms', enc: msNs.enc, dec: msNs.dec, hint: t('how_late_the_strategy_sees_each_event') }));
  }
  const instrument = [F.input(t('symbol'), 'asset.symbol'), F.input(t('tick_size'), 'asset.tick_size', { kind: 'dec', min: 0 }), F.input(t('lot_size'), 'asset.lot_size', { kind: 'dec', min: 0 })];
  const mm = [
    F.input(t('half_spread'), 'strategy.half_spread_ticks', { kind: 'num', min: 0, unit: t('ticks'), hint: t('quotes_sit_this_far_from_the_mid') }),
    F.input(t('quote_size'), 'strategy.qty_lots', { kind: 'int', min: 1, unit: t('lots_2') }),
    F.input(t('max_position'), 'strategy.max_position', { kind: 'int', min: 1, unit: t('lots_2') }),
    F.input(t('quote_every'), 'strategy.interval_ns', { kind: 'num', min: 1, unit: 'ms', enc: msNs.enc, dec: msNs.dec }),
    F.input(t('inventory_skew_2'), 'strategy.skew_ticks_per_lot', { kind: 'num', min: 0, unit: t('ticks_per_lot'), hint: t('quotes_move_away_from_the_side_that') }),
    F.checkbox(t('post_only'), c.strategy.post_only !== false, (on) => { c.strategy.post_only = on; }, { hint: t('a_quote_that_would_cross_the_book') }),
  ];
  const lat = c.latency || (c.latency = { model: 'constant' });
  const latency = [F.select(t('latency_model'), 'latency.model', Object.keys(LATENCY_NAMES).map((m) => [m, LATENCY_NAMES[m]]), {
    wide: true, hint: info('latency', cat.latencies, lat.model), onSet: (v) => { c.latency = { model: v, ...clone(LATENCY_DEFAULTS[v]) }; rerender(); },
  })];
  if (lat.model === 'constant') latency.push(F.input(t('order_entry_delay'), 'latency.entry_ns', { kind: 'num', min: 0, unit: 'ms', enc: msNs.enc, dec: msNs.dec }), F.input(t('response_delay'), 'latency.response_ns', { kind: 'num', min: 0, unit: 'ms', enc: msNs.enc, dec: msNs.dec }));
  if (lat.model === 'feed') latency.push(F.input(t('entry_delay'), 'latency.mul_entry', { kind: 'num', min: 0, unit: t('feed_delay_2') }), F.input(t('response_delay'), 'latency.mul_resp', { kind: 'num', min: 0, unit: t('feed_delay_2') }),
    F.input(t('window'), 'latency.window_ns', { kind: 'num', min: 1, unit: 'ms', enc: msNs.enc, dec: msNs.dec, hint: t('how_far_back_the_feed_delay_is') }));
  if (lat.model === 'cubic') latency.push(F.input(t('minimum_entry_delay'), 'latency.min_entry_ns', { kind: 'num', min: 0, unit: 'ms', enc: msNs.enc, dec: msNs.dec }), F.input(t('seed'), 'latency.seed', { kind: 'int', min: 0 }));
  const fill = [
    F.select(t('queue_model'), 'queue', cat.queues.map((q) => [q.name, QUEUE_NAMES[q.name] || humanize(q.name)]), { wide: true, hint: info('queue', cat.queues, c.queue), onSet: () => rerender() }),
    ...(c.queue === 'prob' ? [F.select(t('probability_rule'), 'queueFn', ['power', 'power2', 'power3', 'log', 'log2'].map((x) => [x, x]), {}), F.input(t('exponent_n'), 'queueN', { kind: 'num', min: 0.01 })] : []),
    F.select(t('exchange_model'), 'exchange', cat.exchanges.map((q) => [q.name, EXCHANGE_NAMES[q.name] || humanize(q.name)]), { wide: true, hint: info('exchange', cat.exchanges, c.exchange) }),
  ];
  const fees = [
    F.input(t('maker_fee'), 'fees.maker_bps', { kind: 'dec', unit: 'bps', optional: true, def: 0, hint: t('negative_is_a_rebate') }), F.input(t('taker_fee'), 'fees.taker_bps', { kind: 'dec', unit: 'bps', optional: true, def: 0 }),
    F.input(t('sell_tax'), 'fees.sell_tax_bps', { kind: 'dec', min: 0, unit: 'bps', optional: true, def: 0 }), F.input(t('fee_per_lot'), 'fees.per_lot', { kind: 'dec', min: 0, optional: true, def: 0 }),
    F.input(t('starting_cash'), 'initial_cash', { kind: 'dec', min: 0 }),
    F.input(t('record_equity_every'), 'record_interval_ns', { kind: 'num', min: 10, unit: 'ms', enc: msNs.enc, dec: msNs.dec }),
  ];
  return [
    group(t('run'), [F.input(t('title'), 'title', { wide: true })]), group(t('market_data'), data), group(t('instrument'), instrument), group(t('market_maker'), mm),
    group(t('latency'), latency), group(t('fills'), fill), group(t('fees_and_recording'), fees, { collapsible: true, open: false, summary: t('advanced') }),
  ];
}
function describeHft(c) {
  const cat = S.catalog.hft, s = c.strategy || {}, d = c.data || {};
  const sum = (kind, list, n) => { const m = list.find((x) => x.name === n); return m ? tk(kind, m.name, m.summary) : ''; };
  const ms = (ns) => `${fmtNum(ns / 1e6, ns % 1e6 ? 2 : 0)}\u00a0ms`;
  const items = [d.source === 'csv' ? t('replays_the_tape_from_the_workspace', { v0: d.file || t('choose_a_file') }) : t('replays_s_of_a_synthetic_hawkes_order', { v0: fmtVal(d.duration_s || 0), v1: fmtVal(d.seed ?? 0), v2: ms(d.feed_latency_ns || 0) }),
    t('a_market_maker_quotes_each_side_at', { v0: plural(s.qty_lots || 0, 'noun_lot_lots'), v1: fmtVal(s.half_spread_ticks), v2: ms(s.interval_ns || 0), v3: plural(s.max_position || 0, 'noun_lot_lots'), v4: s.post_only === false ? '' : t('post_only_2') }),
    t('orders_take', { v0: c.latency && c.latency.model === 'constant' ? t('to_reach_the_exchange_and_to_come', { v0: ms(c.latency.entry_ns || 0), v1: ms(c.latency.response_ns || 0) }) : t('latency_2', { v0: (LATENCY_NAMES[(c.latency || {}).model] || t('modelled')).toLowerCase() }) }),
    t('queue_exchange', { v0: sum('queue', cat.queues, c.queue), v1: sum('exchange', cat.exchanges, c.exchange) })];
  return { title: t('replay_a_tape_with_a_market_maker'), items, after: t('fills_depend_on_the_queue_latency_and') };
}
const hftPage = (box, intent) => configPage(box, intent, {
  key: 'hft', title: t('tick_level'), noun: t('tick_level_run'), action: t('run_tick_level_backtest'), busy: t('running_tick_level_backtest'),
  lede: t('replay_a_tape_with_queue_position_order'),
  path: '/api/hft', body: hftBody, exports: [{ label: t('download_report'), path: '/api/hft/html', suffix: '' }],
  defaults: DEFAULT_HFT,
  presets: () => ({
    [t('default_2')]: DEFAULT_HFT(),
    [t('slow_connection')]: { ...DEFAULT_HFT(), title: t('market_maker_with_20_ms_latency'), latency: { model: 'constant', entry_ns: 20000000, response_ns: 20000000 } },
    [t('probabilistic_queue')]: { ...DEFAULT_HFT(), title: t('market_maker_with_a_probabilistic_queue'), queue: 'prob', queueFn: 'power2', queueN: 2, exchange: 'partial' },
  }),
  form: hftForm, describe: describeHft,
  headline: (r) => `${plural(r.summary.fills, 'noun_fill_fills')}, P&L ${fmtNum(r.summary.pnl, 2)}`,
});

// ---------------------------------------------------------------- world data page
const PIT_INFO = lazy(() => ({
  vintage: [t('vintage'), t('the_provider_states_when_this_value_was')],
  release: [t('release'), t('a_sourced_release_calendar_gives_the_date')],
  captured: [t('captured'), t('first_seen_by_one_of_our_fetches')],
  estimated: [t('estimated'), t('period_end_plus_a_typical_publication_lag')],
}));
const PIT_ORDER = ['vintage', 'release', 'captured', 'estimated'];
const pitLabel = (p) => (PIT_INFO[p] ? PIT_INFO[p][0] : (p ? humanize(p) : t('unknown')));
const pitBadge = (p) => h('span', { class: 'pit pit-' + p, title: PIT_INFO[p] ? PIT_INFO[p][1] : '' }, h('i', { class: 'pit-dot', 'aria-hidden': 'true' }), pitLabel(p));
function pitMark(pit, x, y, r = 3.5) {
  const cls = 'pit-mk pit-' + pit;
  if (pit === 'release') return svg('rect', { class: cls, x: x - r, y: y - r, width: 2 * r, height: 2 * r });
  if (pit === 'captured') return svg('rect', { class: cls, x: x - r, y: y - r, width: 2 * r, height: 2 * r, transform: `rotate(45 ${x} ${y})` });
  return svg('circle', { class: cls, cx: x, cy: y, r });
}
const pitLegend = (counts) => h('ul', { class: 'pit-legend', 'aria-label': t('how_each_value_was_dated') }, PIT_ORDER.map((p) => h('li', { title: PIT_INFO[p][1] },
  svg('svg', { class: 'pit-key', viewBox: '0 0 12 12', width: 12, height: 12, 'aria-hidden': 'true' }, pitMark(p, 6, 6, 3.5)),
  h('span', { text: PIT_INFO[p][0] }), counts && counts[p] ? h('span', { class: 'faint num', text: fmtInt(counts[p]) }) : null)));
const fmtAt = (s) => (s || '').replace('T', ' ').replace(/:\d\dZ$/, t('utc'));
const fmtDay = (s) => (s || '').slice(0, 10);
const nfv = new Map();
function fmtValue(v) {
  const n = Number(v);
  if (v == null || v === '' || !Number.isFinite(n)) return t('n_a');
  const d = Math.abs(n) >= 1000 ? 0 : Math.abs(n) >= 10 ? 2 : 4;
  const key = LANG + d;
  if (!nfv.has(key)) nfv.set(key, new Intl.NumberFormat(LOCALE(), { maximumFractionDigits: d }));
  return (n < 0 ? MINUS : '') + nfv.get(key).format(Math.abs(n));
}
const DAY_MS = 86400000;
const MONTHS = lazy(() => ([t('jan'), t('feb'), t('mar'), t('apr'), t('may'), t('jun'), t('jul'), t('aug'), t('sep'), t('oct'), t('nov'), t('dec')]));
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
 * where its period sits on a calendar axis; a point whose row has a PIT kind carries its shape, with a
 * strip of the kinds under the axis. `spec`: lines [{label, cls, points: [{t0, t1, y, row}]}],
 * onHover(point|null), onPick(point) (optional), label, fmt(value) for the axis (default fmtValue),
 * compact (a shorter chart on wide screens).
 */
function lineChart(host, spec) {
  let hover = -1, picked = null, ro = null;
  const main = spec.lines[0].points;
  const all = spec.lines.flatMap((l) => l.points);
  const pit = 'pit' in main[0].row;
  const fmt = spec.fmt || fmtValue;
  const wrap = h('div', { class: 'wc' });
  host.replaceChildren(wrap);
  function draw() {
    const W = Math.max(260, Math.floor(wrap.clientWidth || 640)), H = W < 520 ? 250 : spec.compact ? 240 : 330;
    const m = { l: 56, r: 14, t: 12, b: pit ? 50 : 30 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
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
        svg('text', { class: 'wc-tick', x: m.l - 8, y: Y(v) + 4, 'text-anchor': 'end' }, fmt(v)));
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
    if (pit) {
      if (main.length <= 160) {
        for (const line of spec.lines) for (const p of line.points) g.append(pitMark(p.row.pit, px(p), Y(p.y), line === spec.lines[0] ? 3.5 : 2.5));
      }
      const stripY = m.t + ph + 30;
      g.append(svg('text', { class: 'wc-tick', x: m.l - 8, y: stripY + 4, 'text-anchor': 'end' }, t('dated')));
      const bw = Math.max(1.5, Math.min(6, pw / (main.length || 1) - 0.5));
      for (const p of main) g.append(svg('rect', { class: 'pit-mk pit-' + p.row.pit, x: px(p) - bw / 2, y: stripY - 5, width: bw, height: 10 }));
    }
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
    g.addEventListener('click', (e) => {
      const i = at(e.clientX);
      if (spec.onPick) picked = main[i].row.period;
      hover = i; draw(); spec.onHover(main[i]);
      if (spec.onPick) spec.onPick(main[i]);
    });
    g.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); set(Math.max(0, Math.min(main.length - 1, (hover < 0 ? main.length : hover) + (e.key === 'ArrowLeft' ? -1 : 1)))); g.focus(); }
      else if (e.key === 'Enter' && hover >= 0 && spec.onPick) { e.preventDefault(); picked = main[hover].row.period; draw(); spec.onPick(main[hover]); g.focus(); }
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
  if (!top.length) return h('p', { class: 'faint', text: t('nothing_to_rank_yet') });
  const vals = top.map((r) => Number(r.value));
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), span = hi - lo || 1;
  const pct = (v) => ((v - lo) / span) * 100, zero = pct(0);
  return h('div', { class: 'bars rank', role: 'img', 'aria-label': t('countries_ranked_by_value', { v0: unit ? ' in ' + unit : '' }) + top.slice(0, 5).map((r) => `${r.name} ${fmtValue(r.value)}`).join(', ') + (top.length > 5 ? t('and_more_2') : '') },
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
  const control = (id, label, node, hint) => h('div', { class: 'field' }, h('label', { class: 'lab', for: id, text: label }), node, hint ? h('span', { class: 'hint', text: hint }) : null);
  const errorBlock = (title, message) => h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), title), h('p', { text: message }));

  const jobBox = h('section', { class: 'job', 'aria-label': t('fetch_progress'), hidden: true });
  const asOfNote = h('p', { class: 'fine wd-asof', text: t('an_as_of_date_means_00_00') });

  // ---- find a series
  const provSel = h('select', { id: 'wd-provider' });
  const queryIn = h('input', { id: 'wd-query', type: 'search', placeholder: t('gdp_inflation_unemployment'), autocomplete: 'off', spellcheck: 'false', maxlength: '200' });
  const searchBtn = h('button', { class: 'btn btn-primary', type: 'button' }, t('search'));
  const provInfo = h('div', { class: 'fine wd-prov' });
  const resultsBox = h('div', { class: 'wd-results', 'aria-live': 'polite' });
  const provider = () => env.providers.find((p) => p.name === provSel.value);
  function renderProvider() {
    const p = provider();
    if (!p) { provInfo.replaceChildren(); return; }
    st.provider = p.name;
    const access = !p.requires_key ? t('no_key_needed') : p.key_present ? t('uses_from_your_environment', { v0: p.env.join(t('and_2')) }) : t('needs_an_api_key_set_in_your', { v0: p.env.join(t('and_2')) });
    put(provInfo, h('p', { lang: 'en', text: p.coverage }), h('p', {}, h('b', { class: p.requires_key && !p.key_present ? 'neg' : null, text: access }), ' ',
      p.verified ? t('checked_live', { verified: p.verified }) : t('not_checked_against_the_live_service'),
      p.terms_url ? h('a', { href: p.terms_url, target: '_blank', rel: 'noopener noreferrer', text: t('terms') }) : null));
  }
  async function search() {
    const q = queryIn.value.trim();
    if (!provSel.value) return;
    if (!q) { queryIn.setAttribute('aria-invalid', 'true'); queryIn.focus(); return; }
    queryIn.removeAttribute('aria-invalid');
    st.query = q;
    searching = true;
    searchBtn.disabled = true; searchBtn.setAttribute('aria-busy', 'true'); searchBtn.replaceChildren(h('span', { class: 'spin' }), t('search'));
    resultsBox.replaceChildren(h('p', { class: 'faint', text: t('searching', { v0: provider().title }) }));
    try {
      st.results = await apiJson('/api/world/search', { method: 'POST', body: { provider: provSel.value, query: q, limit: 50 } });
    } catch (err) {
      st.results = { error: err.message };
    } finally {
      searching = false;
      searchBtn.disabled = false; searchBtn.removeAttribute('aria-busy'); searchBtn.replaceChildren(t('search'));
    }
    renderResults();
  }
  function renderResults() {
    const r = st.results;
    if (!r) {
      resultsBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: t('search_a_provider_by_keyword_for_example') }),
        h('p', {}, t('every_value_is_saved_with_the_time'), h('span', { class: 'mono', text: 'vietquant macro' }), '.')));
      return;
    }
    if (r.error) { resultsBox.replaceChildren(errorBlock(t('the_search_did_not_finish'), r.error)); return; }
    if (!r.series.length) { resultsBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: t('has_no_series_matching_try_a_shorter', { v0: provider() ? provider().title : t('the_provider'), query: r.query }) }))); return; }
    const stored = new Set(env.stored.map((m) => m.id));
    resultsBox.replaceChildren(h('p', { class: 'faint', style: 'margin-bottom: var(--sp-2)', text: t('for', { v0: plural(r.series.length, 'noun_result_results'), query: r.query }) }),
      scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
        h('thead', {}, h('tr', {}, [t('series'), t('title'), t('freq'), t('area'), t('unit')].map((t) => h('th', { text: t })), actsHead())),
        h('tbody', {}, r.series.map((m) => h('tr', {},
          h('td', { class: 'file', text: m.id }), h('td', { class: 'wrap', text: m.title }), h('td', { text: m.frequency }), h('td', { text: m.area }), h('td', { class: 'wrap', text: m.unit }),
          h('td', { class: 'acts' },
            stored.has(m.id) ? h('button', { class: 'btn btn-small', type: 'button', onclick: () => showSeries(m.id) }, t('view')) : null,
            h('button', { class: 'btn btn-small', type: 'button', 'aria-label': t('fetch', { id: m.id }), onclick: () => startJob('/api/world/fetch', { series: [m.id] }) }, stored.has(m.id) ? t('fetch_again') : t('fetch_2')))))))));
  }

  // ---- jobs
  function renderJob() {
    const j = st.job;
    jobBox.hidden = !j;
    if (!j) return;
    const running = j.status === 'running';
    const failed = j.rows.filter((r) => r.status === 'failed');
    const pct = j.total ? Math.round((100 * j.done) / j.total) : 0;
    const summary = j.status === 'failed' ? t('stopped') : t('stored_in_s', { v0: plural(j.ok, 'noun_series_series'), v1: j.failed ? t('failed_2', { failed: j.failed }) : '', v2: fmtNum(j.seconds, 1) });
    put(jobBox,
      h('div', { class: 'job-head' }, running ? h('span', { class: 'spin', 'aria-hidden': 'true' }) : icon(j.status === 'failed' || failed.length ? 'alert' : 'check'), h('b', { text: j.title }),
        h('span', { class: 'muted', role: 'status', text: running ? t('of_done', { v0: fmtInt(j.done), v1: fmtInt(j.total) }) : summary }),
        running ? null : h('button', { class: 'btn btn-small btn-quiet', type: 'button', onclick: () => { st.job = null; renderJob(); } }, t('dismiss'))),
      running ? h('div', { class: 'meter', role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': String(j.total), 'aria-valuenow': String(j.done), 'aria-label': j.title }, h('span', { style: `width:${pct}%` })) : null,
      j.error ? h('p', { class: 'neg', role: 'alert', text: j.error }) : null,
      failed.length ? h('ul', { class: 'job-fails' }, failed.slice(0, 40).map((r) => h('li', {}, h('span', { class: 'mono', text: r.label }), ' ', r.message || r.detail || t('failed')))) : null,
      failed.length > 40 ? h('p', { class: 'faint', text: t('and_more_3', { v0: failed.length - 40 }) }) : null);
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
      announce(st.job.status === 'failed' ? t('the_fetch_stopped') : t('the_fetch_finished'));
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
  const modeSeg = h('div', { class: 'seg', role: 'group', 'aria-label': t('lines_to_draw') });
  const exportLink = h('a', { class: 'btn', role: 'button' }, t('export_csv'));
  const serBox = h('div', { class: 'wd-series', 'aria-live': 'polite' });
  function fillSeriesSelect() {
    serSel.replaceChildren(...env.stored.map((m) => h('option', { value: m.id, text: `${m.id} \u2013 ${m.title}`.slice(0, 90) })));
    if (!env.stored.some((m) => m.id === st.sid)) st.sid = env.stored.length ? env.stored[0].id : '';
    serSel.value = st.sid;
    serSel.disabled = !env.stored.length;
  }
  function renderModes() {
    modeSeg.replaceChildren(...[[false, t('as_of_values')], [true, t('first_release_vs_latest')]].map(([v, l]) => h('button', { type: 'button', 'aria-pressed': String(st.history === v), onclick: () => { st.history = v; renderModes(); renderSeries(); } }, l)));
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
    serBox.replaceChildren(h('p', { class: 'faint', text: t('reading_the_store') }));
    const sid = st.sid;
    try {
      const v = await apiJson('/api/world/series/view?' + seriesQuery());
      if (!alive || sid !== st.sid) return;
      view = v;
    } catch (err) {
      if (!alive) return;
      serBox.replaceChildren(errorBlock(t('this_series_could_not_be_shown'), err.message));
      return;
    }
    st.period = null;
    renderExport();
    renderSeries();
  }
  function renderSeries() {
    chart && chart.destroy(); chart = null;
    if (!env.stored.length) {
      serBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: t('no_series_are_stored_yet') }), h('p', {}, t('search_a_provider_above_and_press_fetch'))));
      return;
    }
    if (!view) return;
    const v = view, m = v.meta;
    if (!v.rows.length) {
      serBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: v.as_of ? t('nothing_in_was_public_at', { id: m.id, v0: fmtAt(v.as_of) }) : t('has_no_values', { id: m.id }) }),
        h('p', { text: v.as_of ? t('clear_the_date_or_pick_a_later') : t('fetch_it_again_from_the_search_results') })));
      return;
    }
    const unit = m.unit ? m.unit + (m.scale ? ` (\u00d710^${m.scale})` : '') : t('no_unit');
    const mk = (row) => { const [t0, t1] = periodSpan(row.period, row.period_end); return { t0, t1, y: Number(row.value), row }; };
    const lines = [{ label: t('latest_visible'), cls: 'wc-latest', points: v.rows.map(mk) }];
    if (st.history) lines.push({ label: t('first_release'), cls: 'wc-first', points: v.first.map(mk) });
    const readout = h('p', { class: 'wd-readout mono', role: 'status' }, t('hover_tap_or_use_the_arrow_keys'));
    const revBox = h('div', { class: 'wd-revs' });
    const hostEl = h('div', { class: 'wd-chart' });
    const counts = v.pit;
    const keyLine = h('ul', { class: 'pit-legend line-legend', 'aria-label': t('lines') }, lines.map((l) => h('li', {}, svg('svg', { class: 'line-key', viewBox: '0 0 24 8', width: 24, height: 8, 'aria-hidden': 'true' }, svg('path', { class: 'wc-line ' + l.cls, d: 'M0 4H24' })), h('span', { text: l.label }))));
    const revised = st.history ? t('of_were_revised_after_first_release', { v0: fmtInt(v.revised), v1: plural(v.rows.length, 'noun_period_periods') }) : null;
    const caption = v.look_ahead
      ? t('showing_the_latest_values_some_may_have')
      : t('showing_what_was_public_at', { v0: fmtAt(v.as_of), v1: v.strict ? t('ignoring_estimated_dates') : '' });
    serBox.replaceChildren(
      h('p', { class: 'statement', text: `${m.title}` }),
      h('p', { class: 'mono faint', style: 'margin-bottom: var(--sp-3)', text: [m.id, m.frequency, unit, m.area, m.seasonal].filter(Boolean).join(' \u00b7 ') }),
      h('p', { class: v.look_ahead ? 'note-block' : 'faint', style: 'margin-bottom: var(--sp-3)' }, v.look_ahead ? h('b', { text: t('look_ahead') }) : null, caption + (revised ? ' ' + revised : ''),
        v.truncated ? t('showing_the_latest_of_periods', { v0: fmtInt(v.rows.length), v1: fmtInt(v.total) }) : ''),
      h('div', { class: 'wd-legends' }, keyLine, pitLegend(counts)),
      hostEl, readout, revBox,
      h('details', { class: 'wd-details' }, h('summary', { text: t('values_as_a_table') }), valuesTable(v, (period) => showRevisions(period))),
      h('details', { class: 'wd-details', ontoggle: (e) => { if (e.target.open && !e.target.dataset.loaded) { e.target.dataset.loaded = '1'; loadFetches(e.target); } } }, h('summary', { text: t('fetch_log') })));
    async function showRevisions(period) {
      st.period = period;
      revBox.replaceChildren(h('p', { class: 'faint', text: t('reading_revisions_of', { period }) }));
      try {
        const r = await apiJson(`/api/world/series/revisions?id=${encodeURIComponent(st.sid)}&period=${encodeURIComponent(period)}`);
        if (!alive || st.period !== period) return;
        revBox.replaceChildren(h('h3', { class: 'section-title', text: t('revisions_of', { period }) }),
          h('p', { class: 'faint', style: 'margin-bottom: var(--sp-2)', text: r.rows.length > 1 ? t('stored_each_row_is_what_a_reader', { v0: plural(r.rows.length, 'noun_value_values') }) : t('only_one_value_is_stored_for_this') }),
          scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
            h('thead', {}, h('tr', {}, [t('known_from'), t('value'), t('dated_by'), t('revision')].map((t, i) => h('th', { class: i === 1 ? 'n' : null, text: t })))),
            h('tbody', {}, r.rows.map((x) => h('tr', {}, h('td', { class: 'num', text: fmtAt(x.available_at) }), h('td', { class: 'n', text: x.value }), h('td', {}, pitBadge(x.pit)), h('td', { class: 'mono', text: x.revision || '' })))))));
      } catch (err) { revBox.replaceChildren(errorBlock(t('revisions_could_not_be_read'), err.message)); }
    }
    chart = lineChart(hostEl, {
      lines, label: t('to_4', { title: m.title, v0: plural(v.rows.length, 'noun_period_periods'), v1: fmtDay(v.rows[0].period_end), v2: fmtDay(v.rows[v.rows.length - 1].period_end) }),
      onHover: (p) => {
        readout.textContent = p ? t('known_from_2', { period: p.row.period, v0: fmtValue(p.row.value), v1: m.unit ? ' ' + m.unit : '', v2: pitLabel(p.row.pit), v3: fmtAt(p.row.available_at), v4: p.row.revisions > 1 ? t('revision_of', { revisions: p.row.revisions }) : '' }) : readout.textContent;
      },
      onPick: (p) => showRevisions(p.row.period),
    });
    if (st.period) { chart.pick(st.period); showRevisions(st.period); }
  }
  function valuesTable(v, onRevs) {
    const rows = v.rows.slice(-200).reverse();
    return scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, [t('period'), t('value'), t('known_from'), t('dated_by'), t('revisions')].map((t, i) => h('th', { class: i === 1 || i === 4 ? 'n' : null, text: t })))),
      h('tbody', {}, rows.map((r) => h('tr', {}, h('td', { class: 'num', text: r.period }), h('td', { class: 'n', text: r.value }), h('td', { class: 'num', text: fmtAt(r.available_at) }), h('td', {}, pitBadge(r.pit)),
        h('td', { class: 'n' }, r.revisions > 1 ? h('button', { class: 'linkish', type: 'button', 'aria-label': t('show_the_revisions_of', { revisions: r.revisions, period: r.period }), onclick: () => onRevs(r.period) }, String(r.revisions)) : '1'))))));
  }
  async function loadFetches(details) {
    try {
      const r = await apiJson('/api/world/series/fetches?id=' + encodeURIComponent(st.sid));
      details.append(scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
        h('thead', {}, h('tr', {}, [t('fetched'), t('source'), t('points'), t('new'), t('revised'), t('unchanged'), t('content_hash')].map((t, i) => h('th', { class: i >= 2 && i <= 5 ? 'n' : null, text: t })))),
        h('tbody', {}, r.fetches.slice().reverse().map((f) => h('tr', {}, h('td', { class: 'num', text: fmtAt(f.fetched_at) }), h('td', { text: f.source }), h('td', { class: 'n', text: fmtInt(f.points) }), h('td', { class: 'n', text: fmtInt(f.new_periods) }), h('td', { class: 'n', text: fmtInt(f.revisions) }), h('td', { class: 'n', text: fmtInt(f.unchanged) }), h('td', { class: 'mono', title: f.content_hash, text: f.content_hash.slice(0, 12) })))))));
    } catch (err) { details.append(errorBlock(t('the_fetch_log_could_not_be_read'), err.message)); }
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
  const customField = control('wd-custom', t('countries_or_groups'), customIn, t('iso3_codes_or_group_names_comma_separated'));
  const pAsOf = h('input', { id: 'wd-pasof', type: 'date' });
  const pStrict = h('input', { id: 'wd-pstrict', type: 'checkbox' });
  const showBtn = h('button', { class: 'btn btn-primary', type: 'button' }, t('show_panel'));
  const syncBtn = h('button', { class: 'btn', type: 'button' }, t('fetch_this_region'));
  const panelExport = h('a', { class: 'btn', role: 'button' }, t('export_csv'));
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
    if (!areas) { panelBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: t('type_at_least_one_iso3_country_code') }))); return; }
    panelBox.replaceChildren(h('p', { class: 'faint', text: t('reading_the_store') }));
    try {
      const p = await apiJson('/api/world/panel?' + panelQuery());
      if (!alive) return;
      panel = p;
    } catch (err) {
      if (!alive) return;
      panelBox.replaceChildren(errorBlock(t('the_panel_could_not_be_built'), err.message));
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
      panelBox.replaceChildren(h('div', { class: 'empty-state' }, h('p', { text: t('concept_panels_are_not_part_of_this') }), h('p', {}, t('you_can_still_fetch_and_chart_single'), h('span', { class: 'mono', text: 'vietquant macro panel' }), '.')));
      return;
    }
    if (!panel) return;
    const p = panel, c = p.coverage;
    if (!p.rows.length) {
      panelBox.replaceChildren(h('div', { class: 'empty-state' },
        h('p', { text: p.as_of ? t('no_country_has_a_value_that_was', { title: p.concept.title, v0: fmtAt(p.as_of) }) : t('no_stored_series_covers_for_this_region', { title: p.concept.title }) }),
        h('p', {}, t('press_fetch_this_region_to_take_the')),
        p.as_of ? h('p', { text: t('if_you_expected_values_clear_the_as') }) : null));
      return;
    }
    const unit = p.concept.unit;
    const share = c.estimated_share == null ? t('n_a') : fmtPct(c.estimated_share, 0);
    const cols = [['name', t('country')], ['value', t('value_2', { v0: unit ? ` (${unit})` : '' }), 'n'], ['period', t('period')], ['available_at', t('known_from')], ['pit', t('dated_by')], ['series_id', t('source')]];
    const rows = sortedRows(p.rows);
    put(panelBox,
      h('p', { class: 'statement', text: t('of', { title: p.concept.title, v0: plural(c.countries, 'noun_country_countries'), v1: fmtInt(c.requested) }) }),
      h('p', { class: 'wd-cover', text: t('of_values_have_an_estimated_date_oldest', { share, v0: c.oldest_period || t('n_a'), v1: c.newest_period || t('n_a'), v2: p.look_ahead ? t('latest_view_look_ahead') : t('as_of') + fmtAt(p.as_of) + '.' }) }),
      p.missing.length ? h('p', { class: 'faint', style: 'margin-top: var(--sp-1)' }, t('no_value_for', { v0: p.missing.length > 14 ? p.missing.slice(0, 14).join(', ') + t('and_more', { v0: p.missing.length - 14 }) : p.missing.join(', ') })) : null,
      p.notes.length ? h('p', { class: 'faint', text: p.notes.join(' ') }) : null,
      h('div', { class: 'wd-legends' }, pitLegend(null)),
      h('div', { class: 'wd-panel-grid' },
        scrollBox({ class: 'tbl-wrap' }, h('table', { class: 'tbl' },
          h('thead', {}, h('tr', {}, cols.map(([key, label, cls]) => h('th', { class: cls || null, 'aria-sort': st.sort.key === key ? (st.sort.dir > 0 ? 'ascending' : 'descending') : 'none' },
            h('button', { class: 'sortbtn', type: 'button', onclick: () => { st.sort = { key, dir: st.sort.key === key ? -st.sort.dir : (key === 'value' ? -1 : 1) }; renderPanel(); } }, label, st.sort.key === key ? h('span', { 'aria-hidden': 'true', text: st.sort.dir > 0 ? '\u2191' : '\u2193' }) : null))))),
          h('tbody', {}, rows.map((r) => h('tr', {}, h('td', { class: 'wrap' }, r.name, ' ', h('span', { class: 'faint mono', text: r.area })), h('td', { class: 'n', text: fmtValue(r.value) }), h('td', { class: 'num', text: r.period }), h('td', { class: 'num', text: fmtAt(r.available_at) }), h('td', {}, pitBadge(r.pit)),
            h('td', { class: 'file', text: r.series_id })))))),
        h('section', { class: 'mm-chart', 'aria-label': t('ranking') }, h('h3', { text: t('ranked_by_value') }), h('p', { text: rows.length > 30 ? t('the_30_highest_values_bar_colour_shows') : t('bar_colour_shows_how_the_date_was') }), rankBars(p.rows, unit))));
  }

  // ---- assemble
  function fillPanelControls() {
    const list = (env.concepts && env.concepts.concepts) || [];
    conSel.replaceChildren(...(list.length ? list.map((c) => h('option', { value: c.id, text: c.title })) : [h('option', { value: '', text: t('no_concepts_available') })]));
    if (!list.some((c) => c.id === st.concept)) st.concept = list.length ? list[0].id : '';
    conSel.value = st.concept;
    conSel.disabled = !list.length;
    regSel.replaceChildren(...env.presets.map((p) => h('option', { value: p.id, text: `${p.label} (${p.members})` })), h('option', { value: 'custom', text: t('custom_list') }));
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
    h('header', { class: 'page-head' }, h('h1', { text: t('world_data') }), h('p', { class: 'lede', text: t('macro_series_from_official_sources_kept_point') }), storeLabel),
    jobBox,
    h('h2', { class: 'section-title', text: t('find_a_series') }),
    h('div', { class: 'wd-bar' }, control('wd-provider', t('provider'), provSel), control('wd-query', t('search'), queryIn), searchBtn),
    provInfo, resultsBox,
    h('h2', { class: 'section-title', text: t('series') }),
    asOfNote,
    h('div', { class: 'wd-bar' }, h('div', { class: 'field wide-field' }, h('label', { class: 'lab', for: 'wd-series', text: t('stored_series') }), serSel),
      control('wd-asof', t('as_of_00_00_utc'), serAsOf),
      h('label', { class: 'field check' }, serStrict, h('span', { class: 'lab', text: t('ignore_estimated_dates') })),
      h('div', { class: 'field seg-field' }, h('span', { class: 'lab', text: t('lines') }), modeSeg), exportLink),
    serBox,
    h('h2', { class: 'section-title', text: t('regions') }),
    asOfNote.cloneNode(true),
    h('div', { class: 'wd-bar' }, control('wd-concept', t('concept'), conSel), control('wd-region', t('region'), regSel), customField,
      control('wd-pasof', t('as_of_00_00_utc'), pAsOf),
      h('label', { class: 'field check' }, pStrict, h('span', { class: 'lab', text: t('ignore_estimated_dates') })), showBtn, syncBtn, panelExport),
    panelBox,
    h('p', { class: 'fine', text: t('values_come_from_the_providers_own_services') })));
  resultsBox.replaceChildren(h('p', { class: 'faint', text: t('reading_providers') }));
  serBox.replaceChildren(h('p', { class: 'faint', text: t('reading_the_store') }));
  panelBox.replaceChildren(h('p', { class: 'faint', text: t('reading_concepts') }));
  renderJob();

  (async () => {
    try {
      const [provs, status, concepts, regs] = await Promise.all([apiJson('/api/world/providers'), apiJson('/api/world/status'), apiJson('/api/world/concepts'), apiJson('/api/world/regions')]);
      if (!alive) return;
      env.providers = provs.providers; env.status = status; env.concepts = concepts; env.presets = regs.presets;
      storeLabel.textContent = t('store', { v0: status.store.split(/[\\/]/).slice(-2).join('/') }); storeLabel.title = t('macro_store', { store: status.store });
      await loadStored();
      if (!alive) return;
    } catch (err) {
      if (!alive) return;
      resultsBox.replaceChildren(errorBlock(t('world_data_could_not_be_read'), err.message));
      serBox.replaceChildren(); panelBox.replaceChildren();
      return;
    }
    const keyless = env.providers.find((p) => p.name === 'worldbank') || env.providers.find((p) => !p.requires_key) || env.providers[0];
    provSel.replaceChildren(...env.providers.map((p) => h('option', { value: p.name, text: p.title + (p.requires_key ? (p.key_present ? t('key_set') : t('key_needed')) : '') })));
    if (!env.providers.length) provSel.append(h('option', { value: '', text: t('no_providers_installed') }));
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

// ---------------------------------------------------------------- ask a research question
const CARD_NF = new Map();
function cardDigits(lang, x, d) {
  const key = lang + d;
  if (!CARD_NF.has(key)) CARD_NF.set(key, new Intl.NumberFormat(lang === 'vi' ? 'vi-VN' : 'en-US', { minimumFractionDigits: d, maximumFractionDigits: d }));
  return (x < 0 && Number(Math.abs(x).toFixed(d)) !== 0 ? MINUS : '') + CARD_NF.get(key).format(Math.abs(x));
}
/** A figure of a Research Card as the card's own language writes it (vi 1.234,5; en 1,234.5), like `vietquant.card.render`. */
function cardMetricText(m, lang) {
  const v = m.value;
  if (v == null) return '\u2014';
  if (m.unit === 'text' || typeof v === 'string') return String(v);
  if (!Number.isFinite(v)) return '\u2014';
  const d = Number.isInteger(m.decimals) ? m.decimals : 2;
  switch (m.unit) {
    case 'pct': return `${cardDigits(lang, v * 100, d)}%`;
    case 'int': return cardDigits(lang, v, 0);
    case 'pp': case 'bps': case 'days': case 'years': case 'usd': return `${cardDigits(lang, v, d)}\u00a0${tl(lang, 'card_unit_' + m.unit)}`;
    case 'vnd': {
      const a = Math.abs(v);
      const [scaled, digits, id] = a >= 1e9 ? [v / 1e9, d, 'card_unit_vnd_bn'] : a >= 1e6 ? [v / 1e6, d, 'card_unit_vnd_m'] : [v, 0, 'card_unit_vnd'];
      return tl(lang, id, { value: cardDigits(lang, scaled, digits) });
    }
    default: return cardDigits(lang, v, d);
  }
}
const CARD_TONE = { supported: 'ok', not_supported: 'bad', refused: 'bad', inconclusive: 'wait', descriptive: '' };
const safeUrl = (u) => (/^https?:\/\//i.test(String(u)) ? String(u) : null);

/** `synthetic(seed=7)` as "synthetic, seed 7" in the card's language; other sources as sent. */
function cardSource(source, w) {
  const m = /^([^(]*)\(seed=(.*)\)$/.exec(source);
  if (!m) return source;
  return `${m[1] === 'synthetic' ? w('card_source_synthetic') : m[1]}, seed ${m[2]}`;
}
/**
 * The provenance line of a card, item for item as `vietquant.card.render` writes it in the exported HTML:
 * data source and seed, data hash, dataset, period, code version, pack, config and result hashes (cut to 12).
 */
function cardProvItems(card, w) {
  const p = card.provenance || {}, items = [];
  const data = p.data;
  let period = p.period;
  const isObj = data && typeof data === 'object';
  if (isObj) {
    if (data.source) items.push(`${w('card_prov_data')}: ${cardSource(String(data.source), w)}`);
    period = data.period || period;
    if (data.fingerprint) items.push(`${w('card_prov_fingerprint')} ${String(data.fingerprint).slice(0, 12)}`);
  } else if (data) items.push(`${w('card_prov_data')}: ${data}`);
  if (p.dataset) items.push(`${w('card_prov_dataset')}: ${p.dataset}`);
  if (period) items.push(String(period).replace(CATALOG.en.card_prov_to, w('card_prov_to')));
  const seeded = isObj && String(data.source || '').includes('seed=');
  if (p.seed != null && p.seed !== '' && !seeded) items.push(`${w('card_prov_seed')} ${p.seed}`);
  if (p.code_version) items.push(`VietQuant ${p.code_version}`);
  if (p.pack) items.push(`${w('card_prov_pack')}: ${p.pack}`);
  if (p.config_hash) items.push(`${w('card_prov_config')} ${String(p.config_hash).slice(0, 12)}`);
  items.push(card.result_sha256 ? `${w('card_prov_result')} ${card.result_sha256.slice(0, 12)}` : w('card_prov_unsealed'));
  return items;
}
/**
 * The card's equity series (its `equity` artifact) as the app's line chart, named for screen readers with the
 * same words and numbers as the picture in `vietquant.card.render`; null when the card carries no series.
 */
function cardEquity(card, w, lang) {
  const series = (card.artifacts || []).find((a) => a.kind === 'series' && (a.role === 'equity' || a.id === 'equity'));
  if (!series || !Array.isArray(series.points) || series.points.length < 2) return null;
  const num = (v) => cardDigits(lang, v, 1);
  const points = series.points.map(([day, v]) => { const t0 = Date.parse(day + 'T00:00:00Z'); return { t0, t1: t0 + DAY_MS, y: Number(v), row: { period: String(day) } }; });
  const ys = points.map((p) => p.y), first = points[0], last = points[points.length - 1];
  const label = `${w('card_equity')}${series.name ? ': ' + series.name : ''}. ${first.row.period} ${num(first.y)}, ${last.row.period} ${num(last.y)}, `
    + `${w('card_low')} ${num(Math.min(...ys))}, ${w('card_high')} ${num(Math.max(...ys))}`;
  const host = h('div');
  const readout = h('p', { class: 'wd-readout num', role: 'status', text: w('card_read_a_point') });
  const chart = lineChart(host, {
    lines: [{ label: w('card_equity'), cls: 'wc-latest', points }], label, compact: true,
    fmt: (v) => cardDigits(lang, v, Number.isInteger(v) ? 0 : 1),
    onHover: (p) => { if (p) readout.textContent = `${p.row.period} ${num(p.y)}`; },
  });
  return { host, readout, chart };
}
/** The Research Card from its JSON, in its own language, with the app's tokens (same sections as `vietquant.card.render.to_html`): `{node, destroy}`. */
function renderCard(card, assessment, findings) {
  const lang = LANGS.includes(card.lang) ? card.lang : LANG;
  const w = (id, vars) => tl(lang, id, vars);
  const ev = card.evidence || {}, prov = card.provenance || {};
  const sec = (title, ...kids) => h('section', { class: 'rc-sec' }, h('h3', { text: title }), ...kids);
  const rows = (pairs) => h('dl', { class: 'vq-dl' }, pairs.map(([k, v]) => h('div', {}, h('dt', { text: k }), h('dd', { text: v }))));
  const prob = (v) => (v == null ? w('card_not_computed') : cardMetricText({ value: v, unit: 'pct', decimals: 0 }, lang));
  const shown = new Set(card.metrics.map((m) => m.key));
  const choice = (prefix, v) => { const id = `${prefix}_${v}`; return tl(lang, id) === id ? String(v) : tl(lang, id); };
  const heads = card.metrics.filter((m) => m.headline).slice(0, 4);
  const rest = card.metrics.filter((m) => !heads.includes(m));
  const evRows = [];
  if (ev.trials && typeof ev.trials === 'object') evRows.push([w('card_trials'), `${fmtInt(ev.trials.n)}${ev.trials.budget ? ` / ${fmtInt(ev.trials.budget)}` : ''}`]);
  // The PBO metric already carries its sampling error, so pbo_se gets a row only without it.
  for (const [key, id, metric = key] of [['deflated_sharpe', 'card_dsr'], ['deflated_sharpe_iid', 'card_dsr_iid'], ['psr', 'card_psr'], ['pbo', 'card_pbo'], ['pbo_se', 'card_pbo_se', 'pbo'], ['prob_oos_loss', 'card_prob_oos_loss']]) {
    if (key in ev && !shown.has(metric)) evRows.push([w(id), prob(ev[key])]);
  }
  if (ev.autocorrelation != null) evRows.push([w('card_autocorrelation'), cardDigits(lang, ev.autocorrelation, 2)]);
  if ('lookahead_audit' in ev) {
    const coverage = 'lookahead_checked' in ev && 'lookahead_candidates' in ev ? ` (${ev.lookahead_checked}/${ev.lookahead_candidates})` : '';
    evRows.push([w('card_audit'), choice('card_audit', ev.lookahead_audit) + coverage]);
  }
  if ('lockbox' in ev) evRows.push([w('card_lockbox'), choice('card_lockbox', ev.lockbox)]);
  if ('n_obs' in ev && !shown.has('n_obs')) evRows.push([w('card_n_obs'), cardDigits(lang, ev.n_obs, 0)]);
  if ('periods_per_year' in ev) evRows.push([w('periods_per_year'), cardDigits(lang, ev.periods_per_year, 0)]);
  if ('return_basis' in ev) evRows.push([w('card_return_basis'), choice('card_basis', ev.return_basis)]);
  if ('reproducible' in ev) evRows.push([w('card_reproducible'), w(ev.reproducible ? 'card_yes' : 'card_no')]);
  const known = new Set(['trials', 'deflated_sharpe', 'deflated_sharpe_iid', 'autocorrelation', 'psr', 'pbo', 'pbo_se', 'prob_oos_loss', 'lookahead_audit', 'lookahead_checked', 'lookahead_candidates', 'lookahead_scope', 'lockbox', 'n_obs', 'reproducible', 'findings', 'rejection_rule', 'eligibility', 'eligibility_reasons', 'periods_per_year', 'return_basis']);
  for (const [key, v] of Object.entries(ev)) if (!known.has(key) && v != null) evRows.push([humanize(key), plain(v)]);
  const reasons = ev.eligibility_reasons?.length ? window.VietQuantDashboard.studyReasons(ev, lang) : '';
  const provItems = cardProvItems(card, w);
  const cost = card.cost || {};
  const kids = [
    h('h2', { class: 'rc-title', text: card.title }),
    h('p', { class: 'statement', text: card.claim }),
    h('ul', { class: 'vq-prov' }, provItems.map((x) => h('li', { text: x }))),
    h('p', { class: 'vq-status rc-verdict' }, h('span', { class: 'vq-dot ' + (CARD_TONE[card.verdict] || ''), 'aria-hidden': 'true' }), `${w('card_verdict')}: `, h('b', { text: w('card_v_' + card.verdict) })),
    ev.eligibility ? h('div', { class: 'fine', text: `${w('card_eligibility')}: ${choice('eligibility', ev.eligibility)}${reasons ? ' · ' + reasons : ''}` }) : null,
    h('dl', { class: 'rc-qa' }, h('dt', { text: w('card_question') }), h('dd', { text: card.question }), card.hypothesis ? h('dt', { text: w('card_hypothesis') }) : null, card.hypothesis ? h('dd', { text: card.hypothesis }) : null,
      ev.rejection_rule ? h('dt', { text: w('card_rejection_rule') }) : null, ev.rejection_rule ? h('dd', { text: ev.rejection_rule }) : null),
  ];
  if (heads.length) kids.push(h('div', { class: 'rc-heads' }, heads.map((m) => h('div', { class: 'vq-kpi' }, h('div', { class: 'l', text: m.label }), h('div', { class: 'v', title: cardMetricText(m, lang), text: cardMetricText(m, lang) }), m.context ? h('div', { class: 'c', text: m.context }) : null))));
  const equity = cardEquity(card, w, lang);
  if (equity) kids.push(sec(w('card_equity'), equity.host, equity.readout));
  if (rest.length) kids.push(sec(w('card_metrics'), rows(rest.map((m) => [m.label + (m.context ? ` (${m.context})` : ''), cardMetricText(m, lang)]))));
  if (evRows.length || findings.length) {
    kids.push(sec(w('card_evidence'), evRows.length ? rows(evRows) : null));
    if (findings.length) kids.push(sec(w('card_findings'), h('ul', { class: 'rc-list' }, findings.map(([severity, title, fix]) => h('li', {}, h('b', { text: `${severity} ` }), title, fix ? ` \u2014 ${fix}` : '')))));
  }
  if ((card.limits || []).length) kids.push(sec(w('card_limits'), h('ul', { class: 'rc-list' }, card.limits.map((x) => h('li', { text: x })))));
  if ((card.sources || []).length) kids.push(sec(w('card_sources'), h('ul', { class: 'rc-list' }, card.sources.map((s) => {
    const name = String(s.name || s.id || ''), url = safeUrl(s.url);
    return h('li', {}, url ? h('a', { href: url, target: '_blank', rel: 'noopener noreferrer', text: name }) : name);
  }))));
  kids.push(sec(w('card_cost'), rows([
    [w('card_wall'), `${cardDigits(lang, cost.wall_s || 0, 3)}\u00a0${w('card_unit_s')}`], [w('card_cpu'), `${cardDigits(lang, cost.cpu_s || 0, 3)}\u00a0${w('card_unit_s')}`],
    [w('card_trial_count'), cardDigits(lang, cost.trials || 0, 0)], [w('card_tokens'), cardDigits(lang, cost.llm_tokens || 0, 0)],
  ])));
  if (prov.command) kids.push(sec(w(assessment?.replay_supported ? 'card_reproduce' : 'card_recorded_command'), h('pre', { class: 'rc-cmd', text: String(prov.command) })));
  if (assessment?.prose_unchecked) kids.push(h('p', { class: 'fine', text: w('card_prose_unchecked') }));
  const seals = ['card', String(card.card_sha256 || '').slice(0, 16), '\u00b7', 'result', String(card.result_sha256 || '').slice(0, 16)].join(' ');
  kids.push(h('p', { class: 'fine', text: `${w('card_disclaimer')} ${seals}` }));
  return { node: h('article', { class: 'rc', lang, 'aria-label': 'Research Card' }, kids), destroy() { if (equity) equity.chart.destroy(); } };
}

/** Any JSON value of a plan or a transcript as one line of text. */
function plain(v, depth = 0) {
  if (v == null || v === '') return t('none');
  if (typeof v === 'number') return fmtVal(v);
  if (typeof v === 'boolean') return t(v ? 'yes' : 'no');
  if (Array.isArray(v)) return v.map((x) => plain(x, depth + 1)).join(', ');
  if (typeof v === 'object') return Object.entries(v).map(([k, x]) => `${humanize(k)}: ${plain(x, depth + 1)}`).join('; ');
  return tk('plan_value', String(v), String(v));
}
/** An arguments object as `key=value` identifiers, the way the command line writes it. */
const argsText = (a) => Object.entries(a || {}).map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`).join(' ');
/** What a question will run: hypothesis, rejection rule, data, budget and the steps, before anything runs. */
function planView(plan) {
  const steps = (plan.steps || []).map((s) => (Array.isArray(s) ? { tool: s[0], args: s[1] } : s));
  return h('section', { class: 'plan', 'aria-label': t('plan') },
    h('h2', { text: t('what_will_run') }),
    h('dl', { class: 'rc-qa' },
      h('dt', { text: t('hypothesis') }), h('dd', { text: plan.hypothesis || t('none') }),
      h('dt', { text: t('rejection_rule') }), h('dd', { text: plan.rejection_rule || t('none') }),
      h('dt', { text: t('data') }), h('dd', { text: plain(plan.data) }),
      h('dt', { text: t('budget') }), h('dd', { text: Number.isInteger(plan.budget) ? plural(plan.budget, 'noun_trial_trials') : plain(plan.budget) }),
      steps.length ? h('dt', { text: t('steps') }) : null,
      steps.length ? h('dd', {}, h('ol', { class: 'rc-steps' }, steps.map((s) => h('li', {}, h('span', { class: 'mono', text: [String(s.tool || s.name || ''), argsText(s.args)].filter(Boolean).join(' ') }))))) : null),
    h('p', { class: 'how' }, t('nothing_has_run_yet_run_the_question'), h('kbd', { text: MOD + '\u00a0\u21b5' }), t('or_the_button_below_the_question')));
}
async function loadRecipes() {
  if (!S.recipes) S.recipes = (await apiJson('/api/recipes')).recipes;
  return S.recipes;
}

function askPage(box, intent) {
  const st = (S.pages.ask ??= { question: '', plan: null, result: null, state: 'idle', error: null, category: '', started: 0, took: 0, at: 0, examples: null });
  if (intent && intent.config) {
    st.question = String(intent.config.question || '');
    st.result = intent.result || null; st.plan = st.result ? st.result.plan : null; st.error = null;
    st.state = st.result ? 'done' : 'idle';
  }
  if (st.state === 'running' || st.state === 'planning') st.state = st.result ? 'done' : st.plan ? 'planned' : 'idle';
  const limits = S.catalog.limits;
  let alive = true, ctl = null, planCtl = null, planTimer = 0, clock = 0, shownCard = null;
  const stage = h('div', { class: 'stage' });
  const bar = h('div', { class: 'run-bar' });
  const qIn = h('textarea', { id: 'ask-q', class: 'ask-in', rows: 6, maxlength: String(limits.ask_max_chars), spellcheck: 'false', autocomplete: 'off', value: st.question, 'aria-describedby': 'ask-q-e ask-q-h' });
  const qErr = h('div', { class: 'err', id: 'ask-q-e', hidden: true, 'aria-live': 'polite' });
  const runBtn = h('button', { class: 'btn btn-primary', type: 'button' });
  const clearBtn = h('button', { class: 'btn btn-quiet', type: 'button' }, t('clear_question'));
  const catSel = h('select', { id: 'ask-cat' });
  const exampleList = h('ul', { class: 'ex-list' });
  const exampleNote = h('p', { class: 'hint faint', role: 'status' });

  function setError(msg) {
    if (msg) { qIn.setAttribute('aria-invalid', 'true'); qErr.replaceChildren(icon('alert'), h('span', { text: msg })); qErr.hidden = false; }
    else { qIn.removeAttribute('aria-invalid'); qErr.hidden = true; qErr.replaceChildren(); }
  }
  const stopClock = () => { clearInterval(clock); clock = 0; };
  function headline(r) {
    const card = r.card, lead = card.metrics.find((m) => m.headline);
    return `${tl(card.lang, 'card_v_' + card.verdict)}${lead ? ` \u00b7 ${lead.label} ${cardMetricText(lead, card.lang)}` : ''}`;
  }
  function exportButtons() {
    const r = st.result, id = r.card.id;
    const file = (kind, label, type, ext) => h('button', { class: 'btn btn-quiet btn-small', type: 'button', onclick: () => download(new Blob([r.exports[kind]], { type }), `vietquant-${id}.${ext}`) }, label);
    const copy = h('button', { class: 'btn btn-quiet btn-small', type: 'button' }, t('copy_command'));
    copy.onclick = async () => {
      try { await copyText(String(r.card.provenance.command || '')); copy.replaceChildren(icon('check'), t('copied')); setTimeout(() => copy.replaceChildren(t('copy_command')), 1600); } catch (err) { toast(err.message); }
    };
    return h('div', { class: 'exports' }, file('json', t('download_json'), 'application/json', 'json'), file('html', t('download_html'), 'text/html', 'html'), file('md', t('download_markdown'), 'text/markdown', 'md'),
      r.card.provenance && r.card.provenance.command ? copy : null);
  }
  function renderBar() {
    const kids = [];
    if (st.state === 'running') {
      const secs = h('span', { class: 'num', text: '0.0\u00a0s' });
      const t0 = st.started;
      stopClock();
      clock = setInterval(() => { secs.textContent = fmtSecs(performance.now() - t0); }, 100);
      kids.push(h('span', { class: 'run-state', role: 'status' }, h('span', { class: 'spin' }), t('running_question'), secs), h('button', { class: 'btn btn-small', type: 'button', onclick: () => { if (ctl) ctl.abort(); } }, t('cancel')));
    } else {
      stopClock();
      if (st.state === 'planning') kids.push(h('span', { class: 'run-state', role: 'status' }, h('span', { class: 'spin' }), t('planning_the_question')));
      else if (st.state === 'cancelled') kids.push(h('span', { class: 'run-state', role: 'status' }, icon('stop'), t('cancelled_nothing_was_kept')));
      else if (st.state === 'failed') kids.push(h('span', { class: 'run-state fail', role: 'status' }, icon('alert'), t('the_question_did_not_run')));
      else if (st.state === 'done') kids.push(h('span', { class: 'run-state ok' }, icon('check'), st.took ? t('finished_in_at', { v0: fmtSecs(st.took), v1: fmtClock(st.at) }) : t('reopened_from_your_recent_runs')), exportButtons());
    }
    bar.replaceChildren(...kids);
    bar.hidden = !kids.length;
  }
  function suggestionList(error) {
    const found = (error.details && error.details.suggestions) || [];
    if (!found.length) return null;
    return h('div', {}, h('p', { class: 'muted', text: t('try_one_of_these_questions_instead') }),
      h('ul', { class: 'ex-list' }, found.map((q) => h('li', {}, h('button', { class: 'ex', type: 'button', onclick: () => pick(q) }, h('span', { class: 'ex-q', text: q }))))));
  }
  function renderStage() {
    stage.removeAttribute('aria-busy');
    if (shownCard) { shownCard.destroy(); shownCard = null; }
    const s = st.state;
    if (s === 'done') {
      const r = st.result;
      shownCard = renderCard(r.card, r.assessment, r.findings);
      put(stage, shownCard.node,
        (r.transcript || []).length ? h('details', { class: 'wd-details' }, h('summary', { text: t('how_it_was_computed') }),
          h('ol', { class: 'rc-steps' }, r.transcript.map((x) => h('li', {}, h('span', { class: 'mono', text: plain(x).slice(0, 600) }))))) : null);
    } else if ((s === 'planned' || s === 'running' || s === 'cancelled') && st.plan) {
      stage.replaceChildren(planView(st.plan));
      if (s === 'running') stage.setAttribute('aria-busy', 'true');
    } else if (s === 'unclear') {
      put(stage, h('section', { class: 'note-block', role: 'status' }, h('b', { text: t('not_understood') }), h('p', { text: t('ask_unclear_hint') })), suggestionList(st.error));
    } else if (s === 'failed') {
      stage.replaceChildren(h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), t('the_question_did_not_run_2')), h('p', { text: st.error.message }),
        h('p', { class: 'muted', text: t('your_question_is_unchanged_adjust_it_and') }),
        h('div', { class: 'actions' }, h('button', { class: 'btn', type: 'button', onclick: run }, t('try_again')))));
    } else if (s === 'planning') {
      stage.replaceChildren(h('div', { class: 'skeleton', 'aria-hidden': 'true' }, h('div', { class: 'sk sk-line' }), h('div', { class: 'sk sk-k' }), h('div', { class: 'sk sk-k' })));
    } else {
      stage.replaceChildren(h('section', { class: 'plan' }, h('h2', { text: t('your_plan_appears_here') }),
        h('p', { text: t('write_a_question_or_pick_an_example') }),
        h('p', { class: 'how', text: t('the_result_is_a_research_card_the') })));
    }
  }
  function render() { renderBar(); renderStage(); }

  async function plan() {
    const q = st.question.trim();
    if (!q) return;
    if (planCtl) planCtl.abort();
    const mine = (planCtl = new AbortController());
    try {
      const r = await apiJson('/api/ask/plan', { method: 'POST', body: { question: q }, signal: mine.signal });
      if (!alive || q !== st.question.trim()) return;
      st.plan = r.plan; st.error = null; st.state = 'planned';
    } catch (err) {
      if (err.name === 'AbortError' || !alive || q !== st.question.trim()) return;
      st.plan = null; st.error = err; st.state = err.code === 'not_understood' ? 'unclear' : 'failed';
    }
    render();
  }
  function onType() {
    st.question = qIn.value;
    setError(null);
    clearTimeout(planTimer);
    if (planCtl) planCtl.abort();
    st.result = null; st.plan = null; st.error = null;
    st.state = st.question.trim() ? 'planning' : 'idle';
    render();
    if (st.state === 'planning') planTimer = setTimeout(plan, 450);
  }
  function pick(question) {
    qIn.value = question;
    onType();
    clearTimeout(planTimer);
    plan();
    stage.scrollIntoView({ block: 'nearest' });
  }
  async function run() {
    if (ctl) return;
    const q = st.question.trim();
    if (!q) { setError(t('write_a_question_first')); qIn.focus(); return; }
    clearTimeout(planTimer);
    if (planCtl) planCtl.abort();
    const mine = (ctl = new AbortController());
    st.state = 'running'; st.started = performance.now(); st.result = null;
    setRunning(true);
    render();
    showResults(resultsBox);
    announce(t('running_question'));
    try {
      const r = await apiJson('/api/ask/run', { method: 'POST', body: { question: q }, signal: mine.signal });
      st.result = r; st.plan = r.plan; st.error = null; st.state = 'done';
      st.took = performance.now() - st.started; st.at = Date.now();
      addHistory('ask', { question: q, title: q.length > 70 ? `${q.slice(0, 69)}\u2026` : q }, r, headline(r));
      announce(t('question_answered'));
    } catch (err) {
      if (err.name === 'AbortError') { st.state = st.plan ? 'cancelled' : 'idle'; announce(t('cancelled')); }
      else { st.error = err; st.state = err.code === 'not_understood' ? 'unclear' : 'failed'; announce(t('error', { message: err.message })); }
    } finally {
      ctl = null;
      if (alive) {
        setRunning(false);
        render();
        if (st.state !== 'idle' && window.matchMedia('(max-width: 760px)').matches) stage.scrollIntoView({ block: 'start' });
      }
    }
  }
  function setRunning(on) {
    busyButton(runBtn, on);
    if (on) runBtn.replaceChildren(h('span', { class: 'spin' }), t('run_question'));
    else runBtn.replaceChildren(t('run_question'), h('kbd', { text: MOD + '\u00a0\u21b5' }));
  }
  runBtn.onclick = run;
  qIn.addEventListener('input', onType);
  clearBtn.onclick = () => { qIn.value = ''; onType(); qIn.focus(); };

  function renderExamples() {
    const list = st.examples;
    if (!list) { exampleNote.textContent = t('reading_the_examples'); exampleList.replaceChildren(); return; }
    if (list.error) { exampleNote.textContent = list.error; exampleList.replaceChildren(); return; }
    const cats = [...new Set(list.map((r) => r.category))];
    if (!cats.includes(st.category)) st.category = '';
    catSel.replaceChildren(h('option', { value: '', selected: st.category === '' }, t('all_examples')), ...cats.map((c) => h('option', { value: c, selected: st.category === c }, tk('recipe_category', c, humanize(c)))));
    const shown = list.filter((r) => !st.category || r.category === st.category);
    exampleNote.textContent = shown.length ? '' : t('no_example_in_this_category');
    exampleList.replaceChildren(...shown.map((r) => h('li', {}, h('button', { class: 'ex', type: 'button', onclick: () => pick(r.question[LANG]) },
      h('span', { class: 'ex-t', text: r.title[LANG] }), h('span', { class: 'ex-q', text: r.question[LANG] })))));
  }
  catSel.onchange = () => { st.category = catSel.value; renderExamples(); };

  const resultsBox = h('section', { class: 'results', 'aria-label': t('results'), tabindex: '-1' }, h('h2', { class: 'sr-only', text: t('results') }), bar, stage);
  const config = h('section', { class: 'config', 'aria-label': t('question') },
    h('div', { class: 'config-body' },
      h('section', { class: 'group' }, h('h2', { text: t('question') }),
        h('div', { class: 'fields' }, h('div', { class: 'field wide' }, h('label', { class: 'lab', for: 'ask-q', text: t('your_question') }), qIn, qErr,
          h('span', { class: 'hint', id: 'ask-q-h', text: t('one_question_about_a_market_a_strategy', { v0: fmtInt(limits.ask_max_chars) }) })))),
      h('details', { class: 'group', open: !st.question }, h('summary', {}, t('example_questions')),
        h('div', { class: 'fields' }, h('div', { class: 'field wide' }, h('label', { class: 'lab', for: 'ask-cat', text: t('category') }), catSel), h('div', { class: 'field wide' }, exampleList, exampleNote)))),
    h('div', { class: 'config-foot' }, runBtn, clearBtn));
  box.append(h('div', { class: 'page' },
    h('header', { class: 'page-head' }, h('h1', { text: t('ask_a_research_question') }),
      h('p', { class: 'lede', text: t('write_a_question_vietquant_plans_the_test') })),
    h('div', { class: 'workbench' }, config, resultsBox),
    h('p', { class: 'fine', text: t('results_are_statistics_on_historical_or') })));
  setRunning(false);
  render();
  renderExamples();
  loadRecipes().then((list) => { st.examples = list; }, (err) => { st.examples = { error: err.message }; }).then(() => { if (alive) renderExamples(); });
  if (st.state === 'planning' || (st.state === 'idle' && st.question.trim())) { st.state = 'planning'; render(); plan(); }
  if (intent && intent.run && st.question.trim()) run();
  return {
    run,
    retheme() {},
    destroy() { alive = false; clearTimeout(planTimer); stopClock(); if (ctl) ctl.abort(); if (planCtl) planCtl.abort(); if (shownCard) shownCard.destroy(); },
  };
}

// ---------------------------------------------------------------- router
const PAGES = lazy(() => [
  { id: 'home', title: t('runs'), mount: homePage },
  { id: 'ask', title: t('ask_a_research_question'), mount: askPage },
  { id: 'backtest', title: t('backtest_2'), mount: backtestPage },
  { id: 'optimize', title: t('optimize'), mount: optimizePage },
  { id: 'factor', title: t('factor_lab'), mount: factorPage },
  { id: 'portfolio', title: t('portfolio'), mount: portfolioPage },
  { id: 'regime', title: t('regimes'), mount: regimePage },
  { id: 'rl', title: t('reinforcement_learning'), mount: rlPage },
  { id: 'book', title: t('order_book'), mount: bookPage },
  { id: 'hft', title: t('tick_level'), mount: hftPage },
  { id: 'live', title: t('live_stream'), mount: livePage },
  { id: 'mm', title: t('market_making'), mount: mmPage },
  { id: 'data', title: t('data'), mount: dataPage },
  { id: 'world', title: t('world_data'), mount: worldPage },
]);
const NAV = lazy(() => [[null, ['home']], [t('research'), ['ask', 'backtest', 'optimize', 'factor', 'portfolio', 'regime', 'rl']], [t('market_microstructure'), ['book', 'hft', 'live', 'mm']], [t('workspace'), ['data', 'world']]]);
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
  document.title = `${page.title} \u2013 VietQuant`;
  main.scrollTop = 0;
  try {
    current = page.mount(main, intent);
  } catch (err) {
    current = null;
    main.append(h('div', { class: 'page' }, h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), t('this_page_could_not_be_shown')), h('p', { text: err.message }),
      h('div', { class: 'actions' }, h('button', { class: 'btn', type: 'button', onclick: () => location.reload() }, t('reload_the_app'))))));
  }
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
    ...PAGES.map((p) => ({ group: t('go_to'), label: p.title, run: () => go(p.id) })),
    { group: t('run'), label: t('run_the_current_page'), run: () => current && current.run && current.run() },
    { group: t('run'), label: t('backtest_the_trend_demo'), run: () => go('backtest', { config: backtestDemo('trend'), run: true }) },
    { group: t('run'), label: t('simulate_the_demo_order_book'), run: () => go('book', { config: clone(demo('book')), run: true }) },
    { group: t('run'), label: t('train_the_demo_rl_agent'), run: () => go('rl', { config: demo('rl'), run: true }) },
    { group: t('run'), label: t('optimize_the_demo_strategy'), run: () => go('optimize', { config: optimizeFrom(DEFAULT_BACKTEST()), run: true }) },
    { group: t('run'), label: t('evaluate_the_demo_factor'), run: () => go('factor', { config: DEFAULT_FACTOR(), run: true }) },
    { group: t('run'), label: t('allocate_the_demo_portfolio'), run: () => go('portfolio', { config: DEFAULT_PORTFOLIO(), run: true }) },
    { group: t('run'), label: t('run_the_tick_level_demo'), run: () => go('hft', { config: DEFAULT_HFT(), run: true }) },
    { group: t('theme'), label: t('use_the_system_theme'), run: () => setTheme('system') },
    { group: t('theme'), label: t('use_the_light_theme'), run: () => setTheme('light') },
    { group: t('theme'), label: t('use_the_dark_theme'), run: () => setTheme('dark') },
    { group: t('language'), label: t('use_vietnamese'), run: () => setLang('vi') },
    { group: t('language'), label: t('use_english'), run: () => setLang('en') },
  ];
  let items = cmds, sel = 0;
  const input = h('input', { type: 'text', placeholder: t('go_to_a_page_or_run_a'), role: 'combobox', 'aria-expanded': 'true', 'aria-controls': 'pal-list', 'aria-label': t('command_palette'), autocomplete: 'off', spellcheck: 'false' });
  const list = h('ul', { id: 'pal-list', role: 'listbox' });
  const close = () => { root.hidden = true; root.replaceChildren(); if (prevFocus && prevFocus.focus) prevFocus.focus(); };
  const exec = (cmd) => { close(); cmd.run(); };
  const draw = () => {
    list.replaceChildren(...(items.length ? items.map((c, i) => h('li', { role: 'option', id: 'pal-' + i, 'aria-selected': String(i === sel), onclick: () => exec(c), onmousemove: () => { if (sel !== i) { sel = i; draw(); } } },
      h('span', { class: 'g', text: c.group }), c.label)) : [h('li', { class: 'none', text: t('no_matching_page_or_command') })]));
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
  root.replaceChildren(h('div', { class: 'pal', role: 'dialog', 'aria-modal': 'true', 'aria-label': t('command_palette') }, input, list,
    h('div', { class: 'foot', 'aria-hidden': 'true' }, h('span', {}, h('kbd', { text: '\u2191' }), ' ', h('kbd', { text: '\u2193' }), ' ', t('move')), h('span', {}, h('kbd', { text: '\u21b5' }), ' ', t('open')), h('span', {}, h('kbd', { text: 'esc' }), ' ', t('close')))));
  root.hidden = false;
  draw();
  input.focus();
}

// ---------------------------------------------------------------- boot
function buildNav() {
  const nav = document.getElementById('nav');
  nav.replaceChildren();
  const byId = Object.fromEntries(PAGES.map((p) => [p.id, p]));
  const pref = themePref();
  const seg = (id, label, buttons) => h('div', { class: 'field' }, h('span', { class: 'lab', id: id + '-lab', text: label }),
    h('div', { class: 'seg full', id: id + '-seg', role: 'group', 'aria-labelledby': id + '-lab' }, buttons));
  document.querySelector('.skip').textContent = t('skip_to_content');
  nav.setAttribute('aria-label', t('sections'));
  document.getElementById('toasts').setAttribute('aria-label', t('notifications'));
  nav.append(h('a', { class: 'wordmark', href: '#/home' }, h('b', { text: 'VietQuant' }), h('span', { id: 'ver', text: S.catalog ? S.catalog.version : '' })));
  const items = h('div', { class: 'nav-items' });
  for (const [title, ids] of NAV) {
    if (title) items.append(h('div', { class: 'nav-group', text: title }));
    for (const id of ids) items.append(h('a', { class: 'nav-item', href: '#/' + id, 'data-id': id, text: byId[id].title }));
  }
  nav.append(items);
  nav.append(h('div', { class: 'nav-spacer' }),
    h('div', { class: 'nav-foot' },
      h('button', { class: 'btn btn-small', type: 'button', onclick: openPalette }, t('commands'), h('kbd', { text: MOD + '\u00a0K' })),
      seg('lang', t('language'), LANGS.map((v) => h('button', { type: 'button', lang: v, 'data-lang': v, 'aria-pressed': String(LANG === v), onclick: () => setLang(v) }, LANG_NAMES[v]))),
      seg('theme', t('theme'), [['system', t('system')], ['light', t('light')], ['dark', t('dark')]].map(([v, l]) => h('button', { type: 'button', 'data-pref': v, 'aria-pressed': String(pref === v), onclick: () => setTheme(v) }, l)))));
}
/** Each language names itself, so the switch reads the same whichever language is on. */
/** A server demo config with its title in the page language (the server names demos in English). */
function demo(key) {
  const d = clone(S.catalog.demos[key]);
  d.title = tk('demo_title', key, d.title);
  return d;
}
const LANG_NAMES = { vi: 'Ti\u1ebfng Vi\u1ec7t', en: 'English' };
function setLang(next) {
  if (next === LANG || !LANGS.includes(next)) return;
  try { localStorage.setItem(LANG_KEY, next); } catch { /* storage disabled: session only */ }
  LANG = next;
  document.documentElement.lang = next;
  buildNav();
  route();
  const on = document.querySelector(`#lang-seg [data-lang="${next}"]`);
  if (on) on.focus();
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
  // The hash names the page, so the skip link moves focus itself: following its #main would route to Runs.
  document.querySelector('.skip').addEventListener('click', (e) => { e.preventDefault(); document.getElementById('main').focus(); });
  buildNav();
  try {
    S.catalog = await apiJson('/api/catalog');
    document.getElementById('ver').textContent = S.catalog.version;
    await refreshFiles().catch(() => {});
  } catch (err) {
    document.getElementById('main').append(h('div', { class: 'page' }, h('section', { class: 'alert', role: 'alert' }, h('h2', {}, icon('alert'), t('the_app_could_not_start')), h('p', { text: err.message }))));
    return;
  }
  route();
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
