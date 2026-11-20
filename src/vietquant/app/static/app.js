/*
 * VietQuant app: hash-routed single page UI over the local JSON API (vietquant.app.server).
 * Vanilla ES2020, no network beyond same-origin fetch/EventSource. Dashboards come from
 * window.VietQuantDashboard.mount (dashboard.js) and are destroyed whenever a page unmounts.
 */
(() => {
'use strict';

// ---------------------------------------------------------------- helpers
const clone = (v) => JSON.parse(JSON.stringify(v));
const isMac = /Mac|iPhone|iPad/.test(navigator.platform || '');
const MOD = isMac ? '\u2318' : 'Ctrl';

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
const fmtBytes = (n) => (n < 1024 ? n + ' B' : n < 1048576 ? (n / 1024).toFixed(1) + ' KB' : (n / 1048576).toFixed(1) + ' MB');
function ago(ts) {
  const s = Math.max(0, (Date.now() - ts) / 1000);
  if (s < 60) return 'just now';
  if (s < 3600) return Math.floor(s / 60) + ' min ago';
  if (s < 86400) return Math.floor(s / 3600) + ' h ago';
  return new Date(ts).toLocaleDateString();
}
function fmtMetric(m) {
  const v = m.value;
  if (v == null) return '\u2014';
  switch (m.format) {
    case 'pct': return (v * 100).toFixed(2) + '%';
    case 'int': case 'periods': return Math.round(v).toLocaleString('en-US');
    case 'bps': return v.toFixed(2) + ' bp';
    case 'money': return v.toLocaleString('en-US', { maximumFractionDigits: 2 });
    default: return Math.abs(v) >= 1e4 ? v.toLocaleString('en-US', { maximumFractionDigits: 0 }) : v.toFixed(Math.abs(v) < 1 ? 4 : 2);
  }
}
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
    if (!ok) throw new Error('Copy is not available in this browser context.');
  }
}

const ICONS = {
  home: 'M3 10.5 12 3l9 7.5M5 9.5V20h5v-6h4v6h5V9.5',
  backtest: 'M3 3v18h18M7 15l4-5 3 3 5-7',
  book: 'M4 6h8M4 12h12M4 18h6M16 6h4M18 18h2',
  live: 'M12 12m-2 0a2 2 0 1 0 4 0 2 2 0 1 0-4 0M6.3 6.3a8 8 0 0 0 0 11.4M17.7 6.3a8 8 0 0 1 0 11.4',
  mm: 'M4 20V10M10 20V4M16 20v-8M22 20H2',
  regime: 'M3 17l4-6 3 3 4-8 3 5M3 21h18M3 3v18',
  rl: 'M4 17c3-9 5 3 8-5s5-1 8-6M4 21h16M4 3v18',
  data: 'M4 6c0-1.7 3.6-3 8-3s8 1.3 8 3-3.6 3-8 3-8-1.3-8-3zM4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3',
};
const icon = (name) => svg('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' }, svg('path', { d: ICONS[name] }));

// ---------------------------------------------------------------- toasts + live region
function announce(text) {
  const n = document.getElementById('announce');
  n.textContent = '';
  setTimeout(() => { n.textContent = text; }, 30);
}
function toast(message, kind = 'error') {
  const box = document.getElementById('toasts');
  const t = h('div', { class: 'toast ' + kind, role: kind === 'error' ? 'alert' : 'status' },
    h('span', { text: message }),
    h('button', { 'aria-label': 'Dismiss', onclick: () => t.remove() }, '\u00d7'));
  box.append(t);
  while (box.children.length > 4) box.firstChild.remove();
  setTimeout(() => t.remove(), kind === 'error' ? 9000 : 3500);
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
    throw new ApiError('Cannot reach the VietQuant server.', 0, 'network');
  }
  if (!res.ok) {
    let message = `Request failed (${res.status}).`, code = 'http';
    try { const j = await res.json(); message = j.error.message; code = j.error.code; } catch { /* non-JSON error */ }
    throw new ApiError(message, res.status, code);
  }
  return res;
}
const apiJson = async (path, opts) => (await api(path, opts)).json();

// ---------------------------------------------------------------- state
const S = { catalog: null, files: [], intent: null, pages: {} };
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
function makeFields(getCfg) {
  const wrap = (label, ctl, { hint, wide, check } = {}) => h('label', { class: 'field' + (wide ? ' wide' : '') + (check ? ' check' : '') },
    check ? [ctl, h('span', { class: 'lab', text: label })] : [h('span', { class: 'lab', text: label }), ctl],
    hint ? h('span', { class: 'hint', text: hint }) : null);
  return {
    input(label, path, { kind = 'text', min, max, step, placeholder, hint, enc, dec, wide, type, onSet } = {}) {
      const cur = getPath(getCfg(), path);
      const inp = h('input', {
        type: type || (kind === 'num' ? 'number' : 'text'), min, max, step: step || (kind === 'num' ? 'any' : null), placeholder,
        inputmode: kind === 'dec' ? 'decimal' : null, autocomplete: 'off', spellcheck: 'false',
        value: cur == null ? '' : String(dec ? dec(cur) : cur),
      });
      inp.addEventListener('input', () => {
        const raw = inp.value.trim();
        let val;
        if (raw === '') val = undefined;
        else if (enc) val = enc(raw);
        else if (kind === 'num') { val = Number(raw); if (!Number.isFinite(val)) return; } else val = raw;
        setPath(getCfg(), path, val);
        if (onSet) onSet(val);
      });
      return wrap(label, inp, { hint, wide });
    },
    select(label, path, options, { hint, wide, onSet } = {}) {
      const cur = getPath(getCfg(), path);
      const opts = options.map(([v, l]) => h('option', { value: v, selected: String(cur ?? '') === String(v) }, l));
      const sel = h('select', {}, opts);
      sel.addEventListener('change', () => {
        setPath(getCfg(), path, sel.value === '' ? undefined : sel.value);
        if (onSet) onSet(sel.value);
      });
      return wrap(label, sel, { hint, wide });
    },
    bool(label, path, { hint, wide, onSet } = {}) {
      const cb = h('input', { type: 'checkbox', checked: !!getPath(getCfg(), path) });
      cb.addEventListener('change', () => { setPath(getCfg(), path, cb.checked || undefined); if (onSet) onSet(cb.checked); });
      return wrap(label, cb, { hint, wide, check: true });
    },
    checkbox(label, checked, onSet, { hint, wide } = {}) {
      const cb = h('input', { type: 'checkbox', checked });
      cb.addEventListener('change', () => onSet(cb.checked));
      return wrap(label, cb, { hint, wide, check: true });
    },
  };
}
const group = (title, fields, { collapsible, open = true } = {}) => (collapsible
  ? h('details', { class: 'group', open }, h('summary', { text: title }), h('div', { class: 'fields' }, fields))
  : h('section', { class: 'group' }, h('h3', { text: title }), h('div', { class: 'fields' }, fields)));

// ---------------------------------------------------------------- stage: skeleton / dashboard host
function makeStage(emptyText) {
  const root = h('div', { class: 'stage' });
  let handle = null, timer = 0;
  const clear = () => {
    if (handle) { handle.destroy(); handle = null; }
    clearInterval(timer);
    root.replaceChildren();
  };
  const stage = {
    root,
    destroy: clear,
    empty(text = emptyText) { clear(); root.append(h('div', { class: 'empty', text })); },
    loading(label, onCancel) {
      clear();
      const t0 = performance.now();
      const secs = h('span', { class: 'mono', text: '0.0s' });
      timer = setInterval(() => { secs.textContent = ((performance.now() - t0) / 1000).toFixed(1) + 's'; }, 100);
      root.append(h('div', { class: 'skeleton-wrap' },
        h('div', { class: 'sk-head' }, h('span', { class: 'spinner' }), label, secs,
          onCancel ? h('button', { class: 'btn small', onclick: onCancel }, 'Cancel') : null),
        h('div', { class: 'sk-kpis' }, Array.from({ length: 8 }, () => h('div', { class: 'sk sk-k' }))),
        h('div', { class: 'sk sk-chart' }), h('div', { class: 'sk sk-chart short' })));
    },
    show(payload) {
      clear();
      const host = h('div', { class: 'dash' });
      root.append(host);
      try {
        handle = window.VietQuantDashboard.mount(host, payload);
      } catch (err) {
        root.replaceChildren(h('div', { class: 'vq-error', text: 'Dashboard error: ' + err.message }));
        toast('The dashboard could not be rendered: ' + err.message);
      }
    },
  };
  return stage;
}

/** Runs one API job at a time per page; shows skeleton, disables the trigger, handles cancel. */
function makeRunner(btn, stage, label) {
  let ctl = null;
  const runner = {
    cancel() { if (ctl) { ctl.abort(); ctl = null; } },
    async run(path, body, onOk) {
      if (ctl) ctl.abort();
      const mine = (ctl = new AbortController());
      btn.disabled = true;
      btn.setAttribute('aria-busy', 'true');
      stage.loading(label, () => mine.abort());
      announce(label + '\u2026');
      try {
        const result = await apiJson(path, { method: 'POST', body, signal: mine.signal });
        if (mine !== ctl) return;
        onOk(result);
        announce(label + ' finished.');
      } catch (err) {
        if (err.name === 'AbortError') { if (mine === ctl) stage.empty('Cancelled.'); return; }
        stage.empty('The run failed. Adjust the configuration and try again.');
        toast(err.message);
        announce('Error: ' + err.message);
      } finally {
        if (mine === ctl) { btn.disabled = false; btn.removeAttribute('aria-busy'); ctl = null; }
      }
    },
  };
  return runner;
}

const runButton = (label = 'Run') => h('button', { class: 'btn primary', type: 'button' }, label, h('kbd', { text: MOD + '\u21b5' }));
const pageHead = (title, sub, ...extra) => h('div', { class: 'page-head' }, h('h1', { text: title }), sub ? h('span', { class: 'sub', text: sub }) : null, h('span', { class: 'spacer' }), ...extra);

// ---------------------------------------------------------------- generic config page (backtest, order book)
function configPage(box, intent, spec) {
  const st = (S.pages[spec.key] ??= { cfg: clone(spec.defaults()), mode: 'form', result: null, runConfig: null });
  if (intent && intent.config) { st.cfg = clone(intent.config); st.result = intent.result || null; st.runConfig = intent.result ? clone(intent.config) : null; st.mode = 'form'; }
  const F = makeFields(() => st.cfg);
  const run = runButton('Run');
  const stage = makeStage(spec.emptyText);
  const runner = makeRunner(run, stage, spec.runLabel);
  const formBox = h('div');
  const jsonArea = h('textarea', { rows: 26, spellcheck: 'false', 'aria-label': 'Raw JSON configuration' });
  const jsonErr = h('div', { class: 'json-err', role: 'status' });
  const jsonBox = h('div', { class: 'json-wrap', hidden: true }, jsonArea, jsonErr,
    h('div', { class: 'toolbar' }, h('button', { class: 'btn small', type: 'button', onclick: () => { try { jsonArea.value = JSON.stringify(JSON.parse(jsonArea.value), null, 2); jsonErr.textContent = ''; } catch (e) { jsonErr.textContent = e.message; } } }, 'Format'),
      h('span', { class: 'hint', text: 'Validated by the server when you run.' })));
  const kpis = h('div');
  const exportBtns = {};
  const segForm = h('button', { type: 'button', 'aria-pressed': 'true' }, 'Form');
  const segJson = h('button', { type: 'button', 'aria-pressed': 'false' }, 'JSON');

  const rerender = () => { formBox.replaceChildren(...spec.form(F, st, rerender)); };
  function readJson() {
    try {
      const v = JSON.parse(jsonArea.value);
      if (v === null || typeof v !== 'object' || Array.isArray(v)) throw new Error('Config must be a JSON object.');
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
      try { st.cfg = readJson(); } catch { toast('Fix the JSON before switching back to the form.'); return; }
      rerender();
    }
    st.mode = mode;
    formBox.hidden = mode === 'json';
    jsonBox.hidden = mode !== 'json';
    segForm.setAttribute('aria-pressed', String(mode === 'form'));
    segJson.setAttribute('aria-pressed', String(mode === 'json'));
  }
  segForm.onclick = () => setMode('form');
  segJson.onclick = () => setMode('json');

  function showResult() {
    const r = st.result;
    kpis.replaceChildren(...(spec.kpis(r).length ? [h('div', { class: 'kpis' }, spec.kpis(r).map((m) => h('div', { class: 'kpi' },
      h('div', { class: 'l', text: m.label }),
      h('div', { class: 'v' + (m.format === 'pct' && m.value != null && /return|cagr/i.test(m.key) ? (m.value >= 0 ? ' pos' : ' neg') : ''), text: fmtMetric(m) }))))] : []));
    stage.show(r.payload);
    for (const b of Object.values(exportBtns)) b.disabled = false;
  }
  async function runNow() {
    let config;
    try { config = st.mode === 'json' ? readJson() : st.cfg; } catch { toast('The JSON configuration is not valid.'); return; }
    if (st.mode === 'json') st.cfg = config;
    kpis.replaceChildren();
    for (const b of Object.values(exportBtns)) b.disabled = true;
    await runner.run(spec.path, config, (result) => {
      st.result = result;
      st.runConfig = clone(config);
      showResult();
      addHistory(spec.key, config, result, spec.headline(result));
    });
  }
  run.onclick = runNow;

  const mkExport = (label, fn) => {
    const b = h('button', { class: 'btn', type: 'button', disabled: true }, label);
    b.onclick = async () => { try { await fn(); } catch (err) { toast(err.message); } };
    exportBtns[label] = b;
    return b;
  };
  const toolbar = h('div', { class: 'toolbar' },
    h('div', { class: 'seg', role: 'group', 'aria-label': 'Editor mode' }, segForm, segJson), run,
    h('span', { class: 'spacer' }),
    mkExport('HTML', async () => {
      const res = await api(spec.htmlPath, { method: 'POST', body: st.runConfig });
      download(await res.blob(), spec.filename + '.html');
    }),
    spec.tearsheetPath ? mkExport('Tearsheet', async () => {
      const res = await api(spec.tearsheetPath, { method: 'POST', body: st.runConfig });
      download(await res.blob(), spec.filename + '-tearsheet.html');
    }) : null,
    mkExport('Payload JSON', async () => download(new Blob([JSON.stringify(st.result.payload)], { type: 'application/json' }), spec.filename + '-payload.json')),
    mkExport('Copy config', async () => { await copyText(JSON.stringify(st.runConfig, null, 2)); toast('Configuration copied.', 'info'); }));

  const demos = spec.demos();
  const demoSel = h('select', { 'aria-label': 'Load demo configuration' }, h('option', { value: '' }, 'Load demo\u2026'),
    Object.keys(demos).map((k) => h('option', { value: k }, k)));
  demoSel.onchange = () => {
    if (!demoSel.value) return;
    st.cfg = clone(demos[demoSel.value]);
    demoSel.value = '';
    jsonArea.value = JSON.stringify(st.cfg, null, 2);
    rerender();
    toast('Demo configuration loaded.', 'info');
  };
  const reset = h('button', { class: 'btn small', type: 'button', onclick: () => { st.cfg = clone(spec.defaults()); jsonArea.value = JSON.stringify(st.cfg, null, 2); rerender(); } }, 'Reset');

  box.append(h('div', { class: 'page' }, pageHead(spec.title, spec.sub), toolbar,
    h('div', { class: 'split' },
      h('div', { class: 'panel side' }, h('div', { class: 'row' }, h('div', { style: 'flex:1' }, demoSel), reset), formBox, jsonBox),
      h('div', {}, kpis, stage.root))));
  rerender();
  if (st.mode === 'json') { const m = st.mode; st.mode = 'form'; setMode(m); }
  if (st.result) showResult(); else stage.empty();
  if (intent && intent.run) runNow();
  return { run: runNow, destroy() { runner.cancel(); stage.destroy(); } };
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

function backtestForm(F, st, rerender) {
  const c = st.cfg, cat = S.catalog;
  const strategies = Object.keys(cat.strategies);
  const stratName = getPath(c, 'strategy.name');
  const def = cat.strategies[stratName];
  const params = def ? def.params : {};
  const isCsv = c.data && c.data.csv !== undefined;
  const symbolsOf = () => {
    if (isCsv) { const f = S.files.find((x) => x.name === c.data.csv); return f && f.symbols ? f.symbols : []; }
    return getPath(c, 'data.synthetic.symbols') || [];
  };
  if (isCsv && !c.data.csv) { const first = S.files.find((f) => !f.error); if (first) c.data.csv = first.name; }
  const bench = h('div', { style: 'grid-column: 1 / -1' });
  const renderBench = () => {
    const syms = symbolsOf();
    if (c.benchmark && !syms.includes(c.benchmark)) syms.push(c.benchmark);
    bench.replaceChildren(F.select('Benchmark', 'benchmark', [['', 'None'], ...syms.map((s) => [s, s])], { wide: true, hint: 'Must be one of the data symbols.' }));
  };
  const dataSeg = (label, active, on) => h('button', { type: 'button', 'aria-pressed': String(active), onclick: on }, label);
  const isPlugin = !isCsv && c.data && c.data.source !== undefined;
  const pl = cat.plugins || { data_sources: [], cost_models: [], slippage_models: [], market_makers: [] };
  const segs = [
    dataSeg('Synthetic universe', !isCsv && !isPlugin, () => { if (isCsv || isPlugin) { c.data = { synthetic: { symbols: ['AAA', 'BBB', 'CCC', 'DDD'], periods: 1260, seed: 7 } }; delete c.benchmark; rerender(); } }),
    dataSeg('Workspace CSV', isCsv, () => { if (!isCsv) { c.data = { csv: (S.files[0] && S.files[0].name) || '' }; delete c.benchmark; rerender(); } }),
  ];
  if (pl.data_sources.length || isPlugin) {
    segs.push(dataSeg('Plugin', isPlugin, () => { if (!isPlugin) { c.data = { source: { name: pl.data_sources[0] || '', params: {} } }; delete c.benchmark; rerender(); } }));
  }
  const dataFields = [
    h('div', { class: 'field wide' }, h('span', { class: 'lab', text: 'Source' }), h('div', { class: 'seg', role: 'group', 'aria-label': 'Data source' }, segs)),
  ];
  if (isPlugin) {
    const names = [...new Set([...pl.data_sources, c.data.source.name].filter(Boolean))];
    dataFields.push(F.select('Data source plugin', 'data.source.name', names.map((n) => [n, n]), { wide: true }),
      h('div', { class: 'note', style: 'padding:0' }, 'Edit plugin parameters (data.source.params) in the JSON view.'));
  } else if (isCsv) {
    const names = S.files.filter((f) => !f.error).map((f) => f.name);
    if (c.data.csv && !names.includes(c.data.csv)) names.push(c.data.csv);
    dataFields.push(names.length
      ? F.select('File', 'data.csv', names.map((n) => [n, n]), { wide: true, onSet: () => { delete c.benchmark; renderBench(); } })
      : h('div', { class: 'note' }, 'No CSV files yet. Upload bars on the ', h('a', { href: '#/data', text: 'Data page' }), '.'));
  } else {
    dataFields.push(
      F.input('Symbols', 'data.synthetic.symbols', { wide: true, enc: listEnc, dec: (v) => v.join(', '), hint: 'Comma separated, 1-64 unique.', onSet: renderBench }),
      F.input('Periods (bars)', 'data.synthetic.periods', { kind: 'num', min: 30, max: 10000, step: 1 }),
      F.input('Seed', 'data.synthetic.seed', { kind: 'num', min: 0, step: 1 }),
      F.input('Start date', 'data.synthetic.start', { type: 'date', enc: (v) => v + 'T00:00:00Z', dec: (v) => String(v).slice(0, 10) }));
  }
  dataFields.push(bench);
  renderBench();

  const strat = [F.select('Strategy', 'strategy.name', strategies.map((s) => [s, s]).concat(def ? [] : [[stratName, stratName]]), {
    wide: true,
    onSet: (v) => { c.strategy = { name: v, params: clone(cat.strategies[v].params) }; delete c.sweep; rerender(); },
  })];
  if (def && def.description) strat.push(h('div', { class: 'note', style: 'padding:0' }, def.description));
  for (const [k, v] of Object.entries(params)) {
    strat.push(typeof v === 'boolean' ? F.bool(k, 'strategy.params.' + k)
      : F.input(k, 'strategy.params.' + k, { kind: typeof v === 'number' ? 'num' : 'text', placeholder: v == null ? 'default (all)' : String(v), enc: v == null ? listEnc : undefined, dec: v == null ? (x) => [].concat(x).join(', ') : undefined }));
  }

  const slipModel = getPath(c, 'slippage.model') || 'none';
  const slip = [F.checkbox('Short selling', !!getPath(c, 'account.allow_short'), (v) => setPath(c, 'account.allow_short', v || undefined))];
  const slipDefs = Object.fromEntries(cat.slippage_models.map((m) => [m.name, m.params]));
  const slipNames = [...cat.slippage_models.map((m) => m.name), ...pl.slippage_models];
  if (!slipNames.includes(slipModel)) slipNames.push(slipModel);
  const slippage = [F.select('Slippage model', 'slippage.model', slipNames.map((n) => [n, n]), {
    onSet: (v) => { c.slippage = slipDefs[v] ? { model: v, ...clone(slipDefs[v]) } : { model: v, params: {} }; rerender(); },
  })];
  for (const k of Object.keys(slipDefs[slipModel] || {})) slippage.push(F.input(k, 'slippage.' + k, { kind: 'dec' }));
  if (!slipDefs[slipModel]) slippage.push(h('div', { class: 'note', style: 'padding:0' }, 'Plugin model: edit slippage.params in the JSON view.'));
  const costPlugin = !!(c.costs && c.costs.model);
  const costFields = [];
  if (pl.cost_models.length || costPlugin) {
    const cn = [...new Set([...pl.cost_models, costPlugin ? c.costs.model : null].filter(Boolean))];
    costFields.push(h('label', { class: 'field wide' }, h('span', { class: 'lab', text: 'Cost model' }),
      h('select', { onchange: (e) => { c.costs = e.target.value ? { model: e.target.value, params: {} } : {}; rerender(); } },
        h('option', { value: '', selected: !costPlugin }, 'Built-in fees'), cn.map((n) => h('option', { value: n, selected: costPlugin && c.costs.model === n }, n)))));
  }
  if (costPlugin) costFields.push(h('div', { class: 'note', style: 'padding:0' }, 'Plugin model: edit costs.params in the JSON view.'));
  else costFields.push(
    F.input('Commission (bps)', 'costs.commission_bps', { kind: 'dec' }), F.input('Sell tax (bps)', 'costs.sell_tax_bps', { kind: 'dec' }),
    F.input('Per-unit fee', 'costs.per_unit', { kind: 'dec' }), F.input('Min commission', 'costs.min_commission', { kind: 'dec' }));

  // sweep
  const numericParams = Object.entries(params).filter(([, v]) => typeof v === 'number').map(([k]) => k);
  const sweepOn = !!c.sweep;
  const sweep = [F.checkbox('Run a parameter sweep', sweepOn, (on) => {
    if (!on) delete c.sweep;
    else if (numericParams.length) {
      const k = numericParams[0];
      c.sweep = { x: { param: k, values: suggestValues(params[k]) }, metric: 'sharpe' };
    } else toast('This strategy has no numeric parameters to sweep.', 'info');
    rerender();
  }, { wide: true })];
  if (sweepOn) {
    const opts = numericParams.map((k) => [k, k]);
    const vals = (axis) => F.input('Values', `sweep.${axis}.values`, { enc: (r) => listEnc(r).map(numOrText), dec: (v) => v.join(', '), hint: 'Comma separated' });
    sweep.push(
      F.select('X parameter', 'sweep.x.param', opts, { onSet: (v) => { c.sweep.x.values = suggestValues(params[v]); rerender(); } }), vals('x'),
      F.select('Y parameter', 'sweep.y.param', [['', '(none)'], ...opts], {
        onSet: (v) => { if (v) c.sweep.y.values = suggestValues(params[v]); else delete c.sweep.y; rerender(); },
      }),
      c.sweep.y ? vals('y') : h('span'),
      F.select('Metric', 'sweep.metric', cat.sweep_metrics.map((m) => [m, m]), { wide: true }),
      h('div', { class: 'note', style: 'padding:0' }, 'Up to 400 grid cells. A deflated Sharpe ratio is reported for the best cell.'));
  }

  const factorOn = !!getPath(c, 'analysis.factor');
  const analysis = [F.checkbox('Factor panel (momentum IC)', factorOn, (on) => {
    if (on) setPath(c, 'analysis.factor', { type: 'momentum', lookback: 126, skip: 21, horizon: 21 });
    else { delete c.analysis.factor; }
    rerender();
  }, { wide: true })];
  if (factorOn) {
    for (const k of ['lookback', 'skip', 'horizon']) analysis.push(F.input(k, 'analysis.factor.' + k, { kind: 'num', min: 0, step: 1 }));
  }
  analysis.push(F.input('Periods / year', 'analysis.periods_per_year', { kind: 'num', min: 1, step: 1, placeholder: '252' }),
    F.input('Rolling window', 'analysis.rolling_window', { kind: 'num', min: 5, step: 1, placeholder: '63' }));

  return [
    group('Run', [F.input('Title', 'title', { wide: true })]),
    group('Data', dataFields),
    group('Strategy', strat),
    group('Account', [F.input('Initial cash', 'account.initial_cash', { kind: 'dec', placeholder: '1000000' }), F.input('Max leverage', 'account.max_leverage', { kind: 'dec', placeholder: '1' }), ...slip]),
    group('Costs & execution', [
      ...costFields,
      ...slippage,
      F.input('Max participation', 'execution.max_participation', { kind: 'dec', placeholder: 'unlimited', hint: 'Share of bar volume, e.g. 0.05' })]),
    group('Parameter sweep', sweep, { collapsible: true, open: sweepOn }),
    group('Analysis', analysis, { collapsible: true, open: factorOn }),
  ];
}

const backtestKpis = (r) => {
  const keys = ['total_return', 'cagr', 'sharpe', 'max_drawdown', 'psr', 'trades', 'fees'];
  const byKey = Object.fromEntries(r.payload.metrics.map((m) => [m.key, m]));
  return keys.filter((k) => byKey[k]).map((k) => byKey[k]);
};
const backtestPage = (box, intent) => configPage(box, intent, {
  key: 'backtest', title: 'Backtest', sub: 'Event-driven bars, next-bar fills',
  path: '/api/backtest', htmlPath: '/api/backtest/html', tearsheetPath: '/api/backtest/tearsheet', filename: 'vietquant-backtest', runLabel: 'Running backtest',
  emptyText: 'Configure a strategy and press Run. Results appear here as an interactive dashboard.',
  defaults: DEFAULT_BACKTEST, demos: () => S.catalog.demos.backtests, form: backtestForm, kpis: backtestKpis,
  headline: (r) => {
    const m = Object.fromEntries(r.payload.metrics.map((x) => [x.key, x]));
    return `Return ${fmtMetric(m.total_return || { value: null })} \u00b7 Sharpe ${fmtMetric(m.sharpe || { value: null })}`;
  },
});

// ---------------------------------------------------------------- regimes page
const REGIME_VOL = ['realized_vol', 'atr_pct', 'garch'];
const REGIME_DIR = ['efficiency_ratio', 'adx', 'variance_ratio', 'hurst', 'regression_r2'];
const REGIME_STRATEGIES = {
  trend: { label: 'Trend following (SMA crossover)', make: () => ({ name: 'sma_crossover', params: { fast: 10, slow: 40 } }), params: [['fast', 'Fast'], ['slow', 'Slow']] },
  reversion: { label: 'Mean reversion (z-score)', make: () => ({ name: 'zscore_reversion', params: { window: 20, entry: 1.5, exit: 0.3, long_only: true } }), params: [['window', 'Window'], ['entry', 'Entry z']] },
};
/** Time span of the configured data, to place train / validation / holdout dates. */
function regimeSpan(c) {
  if (c.data && c.data.csv !== undefined) {
    const f = S.files.find((x) => x.name === c.data.csv);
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
  const note = (text) => h('div', { class: 'note', style: 'padding:0', text });
  const fileSymbols = () => { const f = S.files.find((x) => x.name === (c.data && c.data.csv)); return f && f.symbols ? f.symbols : []; };
  if (isCsv && !c.data.csv) { const first = S.files.find((f) => !f.error); if (first) { c.data.csv = first.name; c.symbol = (first.symbols || [])[0]; } }
  const seg = (label, active, on) => h('button', { type: 'button', 'aria-pressed': String(active), onclick: on }, label);
  const dropStudy = () => { delete c.hmm; delete c.jump; delete c.validation; };
  const dataFields = [h('div', { class: 'field wide' }, h('span', { class: 'lab', text: 'Source' }), h('div', { class: 'seg', role: 'group', 'aria-label': 'Data source' }, [
    seg('Synthetic index', !isCsv, () => { if (isCsv) { c.data = { synthetic: { symbols: [c.symbol || 'IDX'], periods: 3000, seed: 21 } }; dropStudy(); rerender(); } }),
    seg('Workspace CSV', isCsv, () => { if (!isCsv) { c.data = { csv: (S.files[0] && S.files[0].name) || '' }; c.symbol = (S.files[0] && (S.files[0].symbols || [])[0]) || undefined; dropStudy(); rerender(); } }),
  ]))];
  if (isCsv) {
    const names = S.files.filter((f) => !f.error).map((f) => f.name);
    if (c.data.csv && !names.includes(c.data.csv)) names.push(c.data.csv);
    if (!names.length) dataFields.push(h('div', { class: 'note' }, 'No CSV files yet. Upload bars on the ', h('a', { href: '#/data', text: 'Data page' }), '.'));
    else {
      dataFields.push(F.select('File', 'data.csv', names.map((n) => [n, n]), { wide: true, onSet: () => { c.symbol = fileSymbols()[0]; dropStudy(); rerender(); } }));
      dataFields.push(F.select('Symbol', 'symbol', fileSymbols().map((s) => [s, s]), { wide: true }));
    }
  } else {
    dataFields.push(
      F.input('Symbol', 'symbol', { onSet: (v) => { if (v) setPath(c, 'data.synthetic.symbols', [v]); } }),
      F.input('Periods (bars)', 'data.synthetic.periods', { kind: 'num', min: 30, max: 10000, step: 1, onSet: () => dropStudy() }),
      F.input('Seed', 'data.synthetic.seed', { kind: 'num', min: 0, step: 1 }));
  }

  const regime = [
    F.select('Volatility indicator', 'spec.volatility', REGIME_VOL.map((v) => [v, v])),
    F.input('Window', 'spec.vol_window', { kind: 'num', min: 2, step: 1, placeholder: '20' }),
    F.select('Direction indicator', 'spec.direction', REGIME_DIR.map((v) => [v, v])),
    F.input('Window ', 'spec.dir_window', { kind: 'num', min: 2, step: 1, placeholder: '20' }),
    F.input('High-vol quantile', 'spec.vol_quantile', { kind: 'num', min: 0.01, max: 0.99, step: 0.01, placeholder: '0.7' }),
    F.input('Trending quantile', 'spec.dir_quantile', { kind: 'num', min: 0.01, max: 0.99, step: 0.01, placeholder: '0.55' }),
    F.input('Hysteresis', 'spec.hysteresis', { kind: 'num', min: 0, max: 0.49, step: 0.01, placeholder: '0.05' }),
    F.input('Min duration (bars)', 'spec.min_duration', { kind: 'num', min: 1, step: 1, placeholder: '5' }),
    F.input('Percentile window', 'spec.percentile_window', { kind: 'num', min: 10, step: 1, placeholder: '252', wide: true, hint: 'Trailing window for causal percentile ranks.' }),
  ];

  const span = regimeSpan(c);
  const needSpan = () => { toast('Pick a data source with known dates first.'); rerender(); };
  const hmm = [F.checkbox('Fit a Gaussian HMM', !!c.hmm, (on) => {
    if (!on) delete c.hmm;
    else if (!span) return needSpan();
    else c.hmm = { n_states: 2, features: ['ret', 'vol'], train_end: isoAt(span, 0.5) };
    rerender();
  }, { wide: true })];
  if (c.hmm) hmm.push(F.input('States', 'hmm.n_states', { kind: 'num', min: 2, max: 6, step: 1 }), note(`Parameters fitted up to ${String(c.hmm.train_end || 'the whole sample').slice(0, 10)}; probabilities are filtered (causal).`));
  const jump = [F.checkbox('Fit a statistical jump model', !!c.jump, (on) => {
    if (!on) delete c.jump;
    else if (!span) return needSpan();
    else c.jump = { n_states: 2, jump_penalty: 50, train_end: isoAt(span, 0.5) };
    rerender();
  }, { wide: true })];
  if (c.jump) jump.push(
    F.input('States', 'jump.n_states', { kind: 'num', min: 2, max: 4, step: 1 }),
    F.input('Jump penalty', 'jump.jump_penalty', { kind: 'num', min: 0, step: 'any', hint: '0 is k-means; larger values give fewer, longer regimes.' }),
    note(`Centroids fitted up to ${String(c.jump.train_end || 'the whole sample').slice(0, 10)}; labels are online (causal).`));

  const strategies = [];
  for (const [key, def] of Object.entries(REGIME_STRATEGIES)) {
    strategies.push(F.checkbox(def.label, !!c.strategies[key], (on) => {
      if (on) c.strategies[key] = def.make(); else delete c.strategies[key];
      if (!Object.keys(c.strategies).length) { delete c.trades; if (c.validation) delete c.validation.strategy; }
      else if (c.validation && c.validation.strategy && !c.strategies[c.validation.strategy]) c.validation.strategy = Object.keys(c.strategies)[0];
      rerender();
    }, { wide: true }));
    if (c.strategies[key]) for (const [p, label] of def.params) strategies.push(F.input(label, `strategies.${key}.params.${p}`, { kind: 'num', min: 0, step: 'any' }));
  }
  const tradesOn = !!c.trades;
  strategies.push(F.checkbox('Trade-level analysis (R-multiples, bins, heatmap)', tradesOn, (on) => {
    if (!on) delete c.trades;
    else if (!Object.keys(c.strategies).length) toast('Select a strategy first.');
    else c.trades = { risk: 'atr:14', indicators: { er: 'efficiency_ratio:20', vol: 'realized_volatility:20' }, bins: 5, heatmap: ['vol', 'er'] };
    rerender();
  }, { wide: true }));

  const valid = [F.checkbox('Walk-forward validation + holdout', !!c.validation, (on) => {
    if (!on) delete c.validation;
    else if (!span) return needSpan();
    else {
      c.validation = { indicator: 'efficiency_ratio:20', percentile_window: 252, first_is_end: isoAt(span, 0.45), step: Math.max(21, Math.round(span.bars * 0.08)), holdout_start: isoAt(span, 0.85), random: { n: 1000, preserve: 'spells' } };
      const first = Object.keys(c.strategies)[0];
      if (first) c.validation.strategy = first;
    }
    rerender();
  }, { wide: true })];
  if (c.validation) valid.push(
    F.input('Filter indicator', 'validation.indicator', { wide: true, hint: 'Feature spec, e.g. efficiency_ratio:20' }),
    F.input('First IS end', 'validation.first_is_end', { type: 'date', enc: (v) => v + 'T00:00:00Z', dec: (v) => String(v).slice(0, 10) }),
    F.input('Holdout start', 'validation.holdout_start', { type: 'date', enc: (v) => v + 'T00:00:00Z', dec: (v) => String(v).slice(0, 10) }),
    F.input('Step (bars)', 'validation.step', { kind: 'num', min: 1, step: 1 }),
    note('A holdout can be evaluated once per server process; change the filter or data to run again.'));

  return [
    group('Run', [F.input('Title', 'title', { wide: true }), F.input('Seed', 'seed', { kind: 'num', min: 0, step: 1 })]),
    group('Data', dataFields),
    group('Regime definition', regime),
    group('Hidden Markov model', hmm, { collapsible: true, open: !!c.hmm }),
    group('Statistical jump model', jump, { collapsible: true, open: !!c.jump }),
    group('Strategies', strategies, { collapsible: true, open: Object.keys(c.strategies).length > 0 }),
    group('Validation', valid, { collapsible: true, open: !!c.validation }),
  ];
}

const REGIME_KPIS = ['switches', 'switches_single', 'mean_spell', 'short_spells', 'wf_sharpe', 'random_p'];
const regimePage = (box, intent) => configPage(box, intent, {
  key: 'regime', title: 'Regimes', sub: 'Directionality \u00d7 volatility, persistence, validation',
  path: '/api/regime-study', htmlPath: '/api/regime-study/html', filename: 'vietquant-regime-study', runLabel: 'Running regime study',
  emptyText: 'Configure the regime definition and press Run. The study dashboard appears here.',
  defaults: () => S.catalog.demos.regime, demos: () => ({ study: S.catalog.demos.regime }), form: regimeForm,
  kpis: (r) => REGIME_KPIS.map((k) => r.payload.metrics.find((m) => m.key === k)).filter(Boolean),
  headline: (r) => {
    const m = Object.fromEntries(r.payload.metrics.map((x) => [x.key, x]));
    return `${fmtMetric(m.switches || { value: null })} switches \u00b7 OOS Sharpe ${fmtMetric(m.wf_sharpe || { value: null })}`;
  },
});

// ---------------------------------------------------------------- reinforcement learning page
const RL_BOOK = ['vietquant/Execution-v0', 'vietquant/MarketMaking-v0'];
const RL_AGENT_PARAMS = {
  random: [],
  q_learning: [['bins', 'Bins', 1], ['alpha', 'Learning rate'], ['gamma', 'Discount'], ['epsilon_decay', 'Epsilon decay']],
  sarsa: [['bins', 'Bins', 1], ['alpha', 'Learning rate'], ['gamma', 'Discount'], ['epsilon_decay', 'Epsilon decay']],
  linear_q: [['degree', 'Polynomial degree', 1], ['alpha', 'Learning rate'], ['gamma', 'Discount'], ['epsilon_decay', 'Epsilon decay']],
  reinforce: [['degree', 'Polynomial degree', 1], ['alpha', 'Learning rate'], ['gamma', 'Discount']],
  cem: [['degree', 'Polynomial degree', 1], ['population', 'Population', 4], ['rollouts_per_candidate', 'Rollouts per candidate', 1]],
};
const RL_AGENT_DEFAULTS = {
  random: {},
  q_learning: { bins: 4, alpha: 0.1, gamma: 0.9, epsilon_decay: 0.995 },
  sarsa: { bins: 4, alpha: 0.1, gamma: 0.9, epsilon_decay: 0.995 },
  linear_q: { degree: 1, alpha: 0.05, gamma: 0.9, epsilon_decay: 0.998 },
  reinforce: { alpha: 0.1, gamma: 0.95 },
  cem: { population: 16, rollouts_per_candidate: 2 },
};
const RL_BAR_DATA = (seed, symbols) => ({ synthetic: { symbols, periods: 1500, seed } });
/** Per-environment starting points: the same configurations as examples/lab/rl_*.json. */
const RL_ENV_DEFAULTS = {
  'vietquant/Trading-v0': () => clone(S.catalog.demos.rl),
  'vietquant/Portfolio-v0': () => ({
    title: 'RL portfolio \u00b7 cross-entropy method on four synthetic assets', seed: 7,
    env: { id: 'vietquant/Portfolio-v0', config: { data: RL_BAR_DATA(5, ['AAA', 'BBB', 'CCC', 'DDD']), features: ['returns:5', 'realized_volatility:21'], weights: 'long_only', rebalance_every: 5, commission_bps: 2, slippage_bps: 1, episode_length: 60, random_start: true } },
    split: { train_end: '2021-12-31T00:00:00Z' },
    wrappers: [{ name: 'normalize', clip: 3, episodes: 5 }],
    agent: { name: 'cem', params: { population: 16, rollouts_per_candidate: 2, degree: 2 } },
    train: { episodes: 1600, eval_every: 160, eval_episodes: 10 },
    evaluate: { episodes: 30, baselines: ['equal_weight', 'inverse_volatility', 'random'], n_boot: 1000 },
  }),
  'vietquant/Execution-v0': () => ({
    title: 'RL execution \u00b7 REINFORCE buying 60 units in a simulated order book', seed: 3,
    env: { id: 'vietquant/Execution-v0', config: { side: 'buy', quantity: 60, horizon_s: 20, decision_ms: 1000 } },
    agent: { name: 'reinforce', params: { alpha: 0.1, bounds: 'observed' } },
    train: { episodes: 1500, eval_every: 150, eval_episodes: 10 },
    evaluate: { episodes: 30, baselines: ['twap', 'aggressive', 'passive', 'random'], n_boot: 1000 },
  }),
  'vietquant/MarketMaking-v0': () => ({
    title: 'RL market making \u00b7 cross-entropy method in a simulated order book', seed: 3,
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
  const note = (text) => h('div', { class: 'note', style: 'padding:0', text });
  const dateEnc = (v) => v + 'T00:00:00Z';
  const dateDec = (v) => String(v).slice(0, 10);
  const num = (label, path, opts = {}) => F.input(label, path, { kind: 'num', step: 'any', ...opts });

  const envFields = [F.select('Environment', 'env.id', cat.envs.map((e) => [e.id, e.id]), {
    wide: true,
    onSet: (v) => { const next = RL_ENV_DEFAULTS[v](); next.title = next.title || c.title; st.cfg = next; rerender(); },
  })];
  if (info) envFields.push(note(info.summary));
  if (envId === 'vietquant/Execution-v0') {
    envFields.push(F.select('Side', 'env.config.side', [['buy', 'buy'], ['sell', 'sell']]), num('Quantity', 'env.config.quantity', { min: 1 }),
      num('Horizon (s)', 'env.config.horizon_s', { min: 1, max: 600 }), num('Decision interval (ms)', 'env.config.decision_ms', { min: 100, step: 1 }));
  } else if (envId === 'vietquant/MarketMaking-v0') {
    envFields.push(num('Episode (s)', 'env.config.episode_s', { min: 1, max: 600 }), num('Decision interval (ms)', 'env.config.decision_ms', { min: 100, step: 1 }),
      num('Order size', 'env.config.order_size', { min: 1 }), num('Max inventory', 'env.config.max_inventory', { min: 1 }), num('Inventory penalty', 'env.config.inventory_penalty', { min: 0 }));
  } else {
    envFields.push(num('Bars (periods)', 'env.config.data.synthetic.periods', { min: 300, max: 5000, step: 1 }), num('Data seed', 'env.config.data.synthetic.seed', { min: 0, step: 1 }),
      num('Commission (bps)', 'env.config.commission_bps', { min: 0 }), num('Slippage (bps)', 'env.config.slippage_bps', { min: 0 }),
      num('Episode length (bars)', 'env.config.episode_length', { min: 5, max: 1000, step: 1 }),
      F.input('Train until', 'split.train_end', { type: 'date', enc: dateEnc, dec: dateDec }),
      F.input('Test from', 'split.test_start', { type: 'date', enc: dateEnc, dec: dateDec, hint: 'Empty = the first bar after the training period.' }),
      note('Synthetic daily bars start on 2019-01-01. The agent only trains on bars up to "Train until" and is tested on later bars.'));
  }

  const agentName = c.agent.name;
  const agentFields = [F.select('Algorithm', 'agent.name', cat.agents.map((a) => [a, a]), {
    wide: true,
    onSet: (v) => {
      c.agent = { name: v, params: { ...clone(RL_AGENT_DEFAULTS[v] || {}), ...(isBook ? { bounds: 'observed' } : {}) } };
      const per = v === 'cem' ? (c.agent.params.population || 16) * (c.agent.params.rollouts_per_candidate || 1) : 1;
      c.train.episodes = Math.max(per, Math.round((c.train.episodes || 100) / per) * per);
      rerender();
    },
  })];
  for (const [key, label, min] of RL_AGENT_PARAMS[agentName] || []) agentFields.push(num(label, 'agent.params.' + key, { min, placeholder: 'default' }));
  if (agentName === 'cem') agentFields.push(note('Training episodes must be a multiple of population \u00d7 rollouts per candidate.'));

  const train = [
    num('Training episodes', 'train.episodes', { min: 1, max: S.catalog.limits.rl_max_train_episodes, step: 1 }),
    num('Validate every', 'train.eval_every', { min: 0, step: 1, hint: 'Greedy evaluation on training data; 0 = never.' }),
    num('Validation episodes', 'train.eval_episodes', { min: 2, max: 20, step: 1 }),
  ];

  const chosen = new Set((c.evaluate.baselines || []).map((b) => (typeof b === 'string' ? b : b.name)));
  const evalFields = [num('Test episodes', 'evaluate.episodes', { min: 2, max: S.catalog.limits.rl_max_eval_episodes, step: 1 }), num('Bootstrap resamples', 'evaluate.n_boot', { min: 100, max: 5000, step: 1 })];
  for (const name of info ? info.baselines : []) {
    evalFields.push(F.checkbox(name, chosen.has(name), (on) => {
      const list = (c.evaluate.baselines || []).filter((b) => (typeof b === 'string' ? b : b.name) !== name);
      if (on) list.push(name);
      if (!list.length) { toast('Keep at least one baseline.', 'info'); rerender(); return; }
      c.evaluate.baselines = (info.baselines).filter((n) => list.some((b) => (typeof b === 'string' ? b : b.name) === n));
      rerender();
    }));
  }
  evalFields.push(note('The first selected baseline is the reference for paired differences.'));

  const wrappers = c.wrappers ?? (c.wrappers = []);
  const has = (name) => wrappers.find((w) => w.name === name);
  const toggle = (name, make) => (on) => {
    const at = wrappers.findIndex((w) => w.name === name);
    if (on && at < 0) wrappers.push(make()); else if (!on && at >= 0) wrappers.splice(at, 1);
    rerender();
  };
  const wrapFields = [
    F.checkbox('Normalise observations (statistics fitted on training data, then frozen)', !!has('normalize'), toggle('normalize', () => ({ name: 'normalize', clip: 3, episodes: 5 })), { wide: true }),
    F.checkbox('Stack recent observations', !!has('frame_stack'), toggle('frame_stack', () => ({ name: 'frame_stack', k: 2 })), { wide: true }),
  ];
  const stack = wrappers.findIndex((w) => w.name === 'frame_stack');
  if (stack >= 0) wrapFields.push(num('Frames', `wrappers.${stack}.k`, { min: 1, max: 8, step: 1 }));

  return [
    group('Run', [F.input('Title', 'title', { wide: true }), num('Seed', 'seed', { min: 0, step: 1 })]),
    group('Environment', envFields),
    group('Agent', agentFields),
    group('Training', train),
    group('Out-of-sample test', evalFields),
    group('Wrappers', wrapFields, { collapsible: true, open: wrappers.length > 0 }),
  ];
}

const RL_KPIS = ['agent_return', 'best_baseline_return', 'diff_vs_best', 'p_value', 'baselines_beaten'];
const rlPage = (box, intent) => configPage(box, intent, {
  key: 'rl', title: 'RL', sub: 'Train agents, test them out of sample against baselines',
  path: '/api/rl-experiment', htmlPath: '/api/rl-experiment/html', filename: 'vietquant-rl-experiment', runLabel: 'Training agent',
  emptyText: 'Pick an environment and an algorithm, then press Run. Training and the out-of-sample comparison appear here.',
  defaults: () => clone(S.catalog.demos.rl),
  demos: () => Object.fromEntries(Object.entries(RL_ENV_DEFAULTS).map(([id, make]) => [id.split('/')[1].replace(/-v\d+$/, '').toLowerCase(), make()])),
  form: rlForm,
  kpis: (r) => RL_KPIS.map((k) => r.payload.metrics.find((m) => m.key === k)).filter(Boolean),
  headline: (r) => {
    const m = Object.fromEntries(r.payload.metrics.map((x) => [x.key, x]));
    return `agent ${fmtMetric(m.agent_return || { value: null })} \u00b7 beats ${fmtMetric(m.baselines_beaten || { value: null, format: 'int' })} baselines`;
  },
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
  const flow = Object.entries(cat.flow_defaults).map(([k, v]) => (k === 'initial_price'
    ? F.input('initial_price', 'flow.initial_price', { kind: 'dec', placeholder: String(v) })
    : F.input(k, 'flow.' + k, { kind: 'num', placeholder: String(v), step: 'any' })));
  const mmNames = ['avellaneda_stoikov', ...((cat.plugins && cat.plugins.market_makers) || []).filter((n) => n !== 'avellaneda_stoikov')];
  if (maker && !mmNames.includes(c.agent.type)) mmNames.push(c.agent.type);
  const builtinMaker = maker && c.agent.type === 'avellaneda_stoikov';
  const agent = [F.checkbox('Market maker', maker, (on) => {
    if (on) c.agent = { type: 'avellaneda_stoikov' }; else delete c.agent;
    rerender();
  }, { wide: true })];
  if (maker && mmNames.length > 1) {
    agent.push(F.select('Type', 'agent.type', mmNames.map((n) => [n, n]), { wide: true, onSet: (v) => { c.agent = v === 'avellaneda_stoikov' ? { type: v } : { type: v, params: {} }; rerender(); } }));
  }
  if (maker && !builtinMaker) agent.push(h('div', { class: 'note', style: 'padding:0' }, 'Plugin maker: edit agent.params in the JSON view.'));
  if (builtinMaker) for (const [k, v] of Object.entries(cat.agent_defaults)) agent.push(F.input(k, 'agent.' + k, { kind: 'num', placeholder: String(v), min: 0 }));
  return [
    group('Run', [F.input('Title', 'title', { wide: true })]),
    group('Instrument', [
      F.input('Symbol', 'instrument.symbol'), F.input('Tick size', 'instrument.tick_size', { kind: 'dec', placeholder: '0.01' }),
      F.input('Duration (s)', 'duration_s', { kind: 'num', min: 1, max: cat.limits.book_max_duration_s }),
      F.input('Seed', 'seed', { kind: 'num', min: 0, step: 1 }),
      F.input('Depth (levels)', 'depth', { kind: 'num', min: 1, max: 200, step: 1 }),
      F.input('Snapshot (ms)', 'snapshot_interval_ms', { kind: 'num', min: 10, max: 60000, step: 1 })]),
    group('Order flow (advanced)', [...flow, h('div', { class: 'note', style: 'padding:0' }, 'Blank fields use calibrated defaults. Hawkes excitation must stay below decay.')], { collapsible: true, open: false }),
    group('Market maker', agent, { collapsible: true, open: maker }),
  ];
}
const bookPage = (box, intent) => configPage(box, intent, {
  key: 'book', title: 'Order book', sub: 'Hawkes order flow, price-time priority matching',
  path: '/api/book', htmlPath: '/api/book/html', filename: 'vietquant-orderbook', runLabel: 'Simulating order book',
  emptyText: 'Simulate a limit order book and explore it in 3D, as a ladder, depth chart and trade tape.',
  defaults: DEFAULT_BOOK, demos: () => ({ demo: S.catalog.demos.book }), form: bookForm,
  kpis: () => [],
  headline: (r) => `${r.payload.frames.length} snapshots \u00b7 ${r.payload.trades.length} trades`,
});

// ---------------------------------------------------------------- live page
function livePage(box, intent) {
  const st = (S.pages.live ??= { seed: 42, speed: 5, duration: 120, maker: true });
  let running = false;
  const stage = makeStage('Press Start to stream a simulated order book in real time.');
  const btn = h('button', { class: 'btn primary', type: 'button' }, 'Start', h('kbd', { text: MOD + '\u21b5' }));
  const speeds = [0.5, 1, 2, 5, 10, 25, 50, 100, 250, 1000];
  const speed = h('select', { 'aria-label': 'Playback speed' }, speeds.map((s) => h('option', { value: s, selected: s === st.speed }, s + '\u00d7')));
  const seed = h('input', { type: 'number', min: 0, step: 1, value: st.seed, 'aria-label': 'Seed' });
  const maker = h('input', { type: 'checkbox', checked: st.maker });
  const url = () => `/api/live?seed=${encodeURIComponent(st.seed)}&speed=${encodeURIComponent(st.speed)}&duration=${encodeURIComponent(st.duration)}&maker=${st.maker ? 1 : 0}`;
  function start() {
    st.seed = Number(seed.value) || 0; st.speed = Number(speed.value); st.maker = maker.checked;
    running = true;
    btn.firstChild.textContent = 'Stop';
    btn.classList.remove('primary');
    stage.show({ kind: 'live', title: 'Live order book \u00b7 seed ' + st.seed, stream_path: url() });
    announce('Live stream started.');
  }
  function stop() {
    running = false;
    btn.firstChild.textContent = 'Start';
    btn.classList.add('primary');
    stage.empty('Stream stopped. Press Start to open a new one.');
    announce('Live stream stopped.');
  }
  const toggle = () => (running ? stop() : start());
  btn.onclick = toggle;
  const restart = () => { if (running) start(); };
  speed.onchange = restart; seed.onchange = restart; maker.onchange = restart;
  box.append(h('div', { class: 'page' }, pageHead('Live', 'Simulated stream over Server-Sent Events'),
    h('div', { class: 'toolbar' }, btn,
      h('label', { class: 'field check' }, h('span', { class: 'lab', text: 'Speed' }), speed),
      h('label', { class: 'field check' }, h('span', { class: 'lab', text: 'Seed' }), h('span', { style: 'width:92px' }, seed)),
      h('label', { class: 'field check' }, maker, h('span', { class: 'lab', text: 'Market maker' }))),
    stage.root));
  stage.empty();
  if (intent && intent.run) start();
  return { run: toggle, destroy: () => stage.destroy() };
}

// ---------------------------------------------------------------- market making page
function mmChart(title, policies, key, better) {
  const names = Object.keys(policies), vals = names.map((n) => policies[n][key]);
  const lo = Math.min(0, ...vals), hi = Math.max(0, ...vals), span = hi - lo || 1;
  const x0 = 130, w = 250, rowH = 28;
  const x = (v) => x0 + ((v - lo) / span) * w;
  const best = vals.indexOf(better === 'max' ? Math.max(...vals) : Math.min(...vals));
  const el = svg('svg', { viewBox: `0 0 460 ${names.length * rowH + 6}`, role: 'img', 'aria-label': `${title}: ` + names.map((n, i) => `${n} ${vals[i].toFixed(3)}`).join(', ') });
  names.forEach((n, i) => {
    const y = i * rowH + 3, a = Math.min(x(0), x(vals[i])), b = Math.max(x(0), x(vals[i]));
    el.append(svg('text', { x: 0, y: y + 15 }, n),
      svg('rect', { class: 'bar' + (i === best ? ' best' : ''), x: a, y: y + 3, width: Math.max(1, b - a), height: 16, rx: 2 }, svg('title', {}, `${n}: ${vals[i]}`)),
      svg('text', { x: Math.min(b + 6, 400), y: y + 15 }, vals[i].toFixed(Math.abs(vals[i]) < 10 ? 3 : 1)));
  });
  el.append(svg('line', { class: 'axis', x1: x(0), x2: x(0), y1: 0, y2: names.length * rowH + 3 }));
  return h('div', { class: 'panel mm-chart' }, h('h3', { text: title + (better === 'max' ? ' (higher is better)' : ' (lower is better)') }), el);
}
function mmResult(r) {
  const cols = [['mean_reward', 'Mean reward'], ['std_reward', 'Std reward'], ['mean_final_pnl', 'Mean final PnL'], ['mean_abs_inventory', 'Mean |inventory|'], ['mean_fills_per_step', 'Fills / step']];
  const best = (key, dir) => { const v = Object.entries(r.policies).map(([n, p]) => [n, p[key]]); return v.reduce((a, b) => (dir === 'max' ? (b[1] > a[1] ? b : a) : (b[1] < a[1] ? b : a)))[0]; };
  const bestReward = best('mean_reward', 'max');
  return h('div', {},
    h('p', { class: 'fine', text: `${r.episodes} episodes \u00b7 ${r.episode_s}s each \u00b7 seeds ${r.seed}\u2026${r.seed + r.episodes - 1}. Baselines for any learned policy to beat.` }),
    h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, h('th', { text: 'Policy' }), cols.map(([, l]) => h('th', { class: 'n', text: l })))),
      h('tbody', {}, Object.entries(r.policies).map(([name, p]) => h('tr', {},
        h('td', {}, name, name === bestReward ? h('span', { class: 'tag', style: 'margin-left:8px', text: 'best reward' }) : null),
        cols.map(([k]) => h('td', { class: 'n', text: p[k].toFixed(Math.abs(p[k]) < 10 ? 4 : 2) }))))))),
    h('div', { class: 'charts' }, mmChart('Mean reward', r.policies, 'mean_reward', 'max'), mmChart('Mean |inventory|', r.policies, 'mean_abs_inventory', 'min'), mmChart('Fills per step', r.policies, 'mean_fills_per_step', 'max')));
}
function mmPage(box, intent) {
  const st = (S.pages.mm ??= { cfg: { episodes: 5, seed: 0, episode_s: 60 }, result: null });
  if (intent && intent.config) { st.cfg = { ...st.cfg, ...intent.config }; st.result = intent.result || null; }
  const F = makeFields(() => st.cfg);
  const run = runButton('Evaluate');
  const sk = makeStage('Evaluate reference quoting policies on the market-making environment.');
  const runner = makeRunner(run, sk, 'Evaluating market makers');
  const lim = S.catalog.limits;
  async function runNow() {
    await runner.run('/api/mm-eval', st.cfg, (r) => {
      st.result = r;
      sk.destroy();
      sk.root.replaceChildren(mmResult(r));
      const best = Object.entries(r.policies).sort((a, b) => b[1].mean_reward - a[1].mean_reward)[0];
      addHistory('mm', clone(st.cfg), null, `Best: ${best[0]} (${best[1].mean_reward.toFixed(3)})`, 'Market-making baselines');
    });
  }
  run.onclick = runNow;
  box.append(h('div', { class: 'page' }, pageHead('Market making', 'Reference policies on the RL environment'),
    h('div', { class: 'toolbar' }, run,
      h('div', { style: 'display:flex;gap:10px;align-items:end' }, ...[
        F.input('Episodes', 'episodes', { kind: 'num', min: 1, max: lim.mm_max_episodes, step: 1 }),
        F.input('Seed', 'seed', { kind: 'num', min: 0, step: 1 }),
        F.input('Episode (s)', 'episode_s', { kind: 'num', min: 1, max: lim.mm_max_episode_s })].map((f) => { f.style.width = '110px'; return f; }))),
    sk.root));
  if (st.result) sk.root.replaceChildren(mmResult(st.result)); else sk.empty();
  if (intent && intent.run) runNow();
  return { run: runNow, destroy() { runner.cancel(); } };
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
  const tableBox = h('div'), previewBox = h('div'), inspectBox = h('div');
  const stage = makeStage('');
  const nameIn = h('input', { type: 'text', 'aria-label': 'File name', placeholder: 'bars.csv', spellcheck: 'false' });
  const replace = h('input', { type: 'checkbox' });
  const fileIn = h('input', { type: 'file', accept: '.csv,text/csv', 'aria-label': 'CSV file' });
  const up = h('button', { class: 'btn primary', type: 'button', disabled: true }, 'Upload');
  const wsLabel = h('span', { class: 'sub mono' });
  let pending = null;
  const setFile = (f) => {
    pending = f;
    up.disabled = !f;
    if (f) nameIn.value = safeName(f.name);
  };
  fileIn.onchange = () => setFile(fileIn.files[0] || null);
  async function upload() {
    if (!pending) return;
    if (pending.size > S.catalog.limits.csv_bytes) { toast('That file exceeds the 20 MB limit.'); return; }
    const name = safeName(nameIn.value || pending.name);
    up.disabled = true;
    try {
      const text = await pending.text();
      const info = await apiJson(`/api/data?name=${encodeURIComponent(name)}${replace.checked ? '&replace=1' : ''}`, { method: 'POST', type: 'text/csv', body: text });
      toast(`Uploaded ${info.name}: ${info.rows.toLocaleString('en-US')} bars, ${info.symbols.length} symbols.`, 'info');
      announce('Upload complete.');
      fileIn.value = ''; setFile(null);
      await load();
      preview(info.name);
    } catch (err) {
      toast(err.message);
    } finally { up.disabled = !pending; }
  }
  up.onclick = upload;
  const drop = h('div', { class: 'drop' },
    h('div', {}, h('b', { text: 'Upload bars' }), h('span', { class: 'hint', text: '  symbol,timestamp,open,high,low,close,volume \u00b7 ISO-8601 timestamps with UTC offset \u00b7 max 20 MB' })),
    fileIn,
    h('div', { class: 'fields' }, h('label', { class: 'field' }, h('span', { class: 'lab', text: 'Save as' }), nameIn),
      h('label', { class: 'field check' }, replace, h('span', { class: 'lab', text: 'Replace if exists' })), up));
  for (const ev of ['dragenter', 'dragover']) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); });
  for (const ev of ['dragleave', 'drop']) drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); });
  drop.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) { fileIn.value = ''; setFile(f); } });

  async function preview(name) {
    try {
      const p = await apiJson('/api/data/' + encodeURIComponent(name));
      st.preview = p;
      renderPreview();
    } catch (err) { toast(err.message); }
  }
  async function inspect(name) {
    inspectBox.replaceChildren(h('h2', { class: 'sec', text: `Data quality \u00b7 ${name}` }), stage.root);
    stage.loading('Inspecting data');
    announce('Inspecting ' + name + '\u2026');
    try {
      const r = await apiJson(`/api/data/${encodeURIComponent(name)}/inspect`, { method: 'POST', body: {} });
      stage.show(r.payload);
      announce('Inspection finished.');
    } catch (err) {
      stage.empty('The file could not be inspected.');
      toast(err.message);
    }
    inspectBox.scrollIntoView({ block: 'start', behavior: 'smooth' });
  }
  function renderPreview() {
    const p = st.preview;
    if (!p) { previewBox.replaceChildren(); return; }
    previewBox.replaceChildren(h('h2', { class: 'sec', text: `Preview \u00b7 ${p.name}` }),
      p.error ? h('div', { class: 'vq-error', text: p.error }) : h('span'),
      h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
        h('thead', {}, h('tr', {}, p.header.map((c) => h('th', { text: c })))),
        h('tbody', {}, p.preview.map((r) => h('tr', {}, r.map((c, i) => h('td', { class: i >= 2 ? 'n' : '', text: c }))))))));
  }
  function renderTable() {
    wsLabel.textContent = S.workspace || '';
    if (!S.files.length) { tableBox.replaceChildren(h('div', { class: 'empty', text: 'No CSV files in the workspace yet. Upload one above.' })); return; }
    tableBox.replaceChildren(h('div', { class: 'tbl-wrap' }, h('table', { class: 'tbl' },
      h('thead', {}, h('tr', {}, ['Name', 'Size', 'Symbols', 'Rows', 'From', 'To', ''].map((t, i) => h('th', { class: i === 1 || i === 3 ? 'n' : '', text: t })))),
      h('tbody', {}, S.files.map((f) => h('tr', {},
        h('td', { text: f.name }), h('td', { class: 'n', text: fmtBytes(f.size) }),
        h('td', { text: f.error ? '' : (f.symbols.length > 4 ? f.symbols.slice(0, 4).join(', ') + ` +${f.symbols.length - 4}` : f.symbols.join(', ')) }),
        h('td', { class: 'n', text: f.error ? '' : f.rows.toLocaleString('en-US') }),
        h('td', { class: 'mono', text: f.error ? '' : (f.start || '').slice(0, 10) }), h('td', { class: 'mono', text: f.error ? '' : (f.end || '').slice(0, 10) }),
        h('td', { style: 'text-align:right' },
          f.error ? h('span', { class: 'neg', text: f.error }) : null,
          h('button', { class: 'btn small', type: 'button', onclick: () => preview(f.name) }, 'Preview'), ' ',
          f.error ? null : h('button', { class: 'btn small', type: 'button', onclick: () => inspect(f.name) }, 'Inspect'), ' ',
          f.error ? null : h('button', { class: 'btn small', type: 'button', onclick: () => go('backtest', { config: { ...DEFAULT_BACKTEST(), title: 'Backtest on ' + f.name, data: { csv: f.name }, benchmark: undefined } }) }, 'Backtest'))))))));
  }
  async function load() {
    try { await refreshFiles(); } catch (err) { toast(err.message); }
    renderTable();
  }
  box.append(h('div', { class: 'page' }, pageHead('Data', 'Workspace CSV bars', wsLabel), drop, tableBox, previewBox, inspectBox));
  tableBox.append(h('div', { class: 'empty', text: 'Loading\u2026' }));
  renderPreview();
  load();
  return { run: () => fileIn.click(), destroy() { stage.destroy(); } };
}

// ---------------------------------------------------------------- home
const CARDS = [
  { icon: 'backtest', title: 'Run demo backtest', text: 'SMA trend on a synthetic universe with a parameter sweep.', route: 'backtest', demo: 'trend' },
  { icon: 'regime', title: 'Detect market regimes', text: 'Directionality \u00d7 volatility, HMM, regime-gated strategies and walk-forward validation.', route: 'regime', demo: true },
  { icon: 'rl', title: 'Train an RL agent', text: 'Q-learning, REINFORCE or CEM in trading, portfolio, execution and market-making environments, tested out of sample against baselines.', route: 'rl', demo: true },
  { icon: 'book', title: 'Simulate order book', text: '3D book, ladder and depth with a market maker.', route: 'book', demo: true },
  { icon: 'live', title: 'Go live', text: 'Stream a simulated book over SSE at up to 1000\u00d7.', route: 'live' },
  { icon: 'mm', title: 'Evaluate market makers', text: 'Compare reference quoting policies.', route: 'mm' },
];
function homePage(box) {
  const cardEls = CARDS.map((c) => h('button', { class: 'card', type: 'button', onclick: () => {
    const intent = { run: true };
    if (c.route === 'backtest') intent.config = S.catalog.demos.backtests[c.demo];
    if (c.route === 'book') intent.config = S.catalog.demos.book;
    if (c.route === 'regime') intent.config = S.catalog.demos.regime;
    if (c.route === 'rl') intent.config = S.catalog.demos.rl;
    go(c.route, intent);
  } }, h('b', {}, icon(c.icon), c.title), h('span', { text: c.text })));
  const names = { backtest: 'Backtest', book: 'Order book', mm: 'Market making', regime: 'Regimes', rl: 'RL' };
  const recent = history.length
    ? h('div', { class: 'list' }, history.map((e) => h('div', { class: 'row' },
      h('span', { class: 'tag', text: names[e.kind] || e.kind }),
      h('span', { class: 't', text: e.title }), h('span', { class: 'm', text: e.headline || '' }), h('span', { class: 'm', text: ago(e.at) }),
      h('button', { class: 'btn small', type: 'button', onclick: () => go(e.kind, { config: e.config, result: e.result, run: !e.result }) }, e.result ? 'Open' : 'Run again'))))
    : h('div', { class: 'empty', text: 'Nothing yet. Runs from this session appear here; configurations are remembered on this device.' });
  box.append(h('div', { class: 'page' },
    h('div', { class: 'hero' }, h('h1', { text: 'VietQuant' }),
      h('p', { text: 'A quantitative research kit: event-driven multi-asset backtests with next-bar fills, a limit order book driven by synthetic Hawkes order flow, live simulated streams and market-making baselines. Everything runs locally on your machine.' })),
    h('h2', { class: 'sec', text: 'Quick start' }), h('div', { class: 'cards' }, cardEls),
    h('div', { class: 'cols' },
      h('div', { class: 'panel' }, h('h3', { text: 'Backtest' }), h('p', { text: 'Pick a strategy, costs and slippage; sweep two parameters and read the deflated Sharpe.' })),
      h('div', { class: 'panel' }, h('h3', { text: 'Order book' }), h('p', { text: 'Hawkes order flow with an Avellaneda\u2013Stoikov maker, visualised in 3D.' })),
      h('div', { class: 'panel' }, h('h3', { text: 'Keyboard' }), h('p', {}, h('kbd', { text: MOD + ' K' }), ' command palette \u00b7 ', h('kbd', { text: MOD + ' \u21b5' }), ' run'))),
    h('h2', { class: 'sec', text: 'Recent runs' }), recent,
    h('p', { class: 'fine', style: 'margin-top:20px', text: 'Simulated results on synthetic or caller-supplied data are not evidence of tradable performance.' })));
  return { destroy() {} };
}

// ---------------------------------------------------------------- router
const PAGES = [
  { id: 'home', title: 'Home', mount: homePage },
  { id: 'backtest', title: 'Backtest', mount: backtestPage },
  { id: 'regime', title: 'Regimes', mount: regimePage },
  { id: 'rl', title: 'RL', mount: rlPage },
  { id: 'book', title: 'Order book', mount: bookPage },
  { id: 'live', title: 'Live', mount: livePage },
  { id: 'mm', title: 'Market making', mount: mmPage },
  { id: 'data', title: 'Data', mount: dataPage },
];
let current = null, currentId = null;
function route() {
  const id = (location.hash.match(/^#\/(\w+)/) || [])[1];
  const page = PAGES.find((p) => p.id === id) || PAGES[0];
  if (current) current.destroy();
  const main = document.getElementById('main');
  main.replaceChildren();
  const intent = S.intent;
  S.intent = null;
  currentId = page.id;
  for (const a of document.querySelectorAll('.nav-item')) {
    if (a.dataset.id === page.id) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
  document.title = page.title + ' \u00b7 VietQuant';
  try {
    current = page.mount(main, intent);
  } catch (err) {
    current = null;
    main.append(h('div', { class: 'vq-error', text: 'This page failed to load: ' + err.message }));
    toast('This page failed to load.');
  }
  main.scrollTop = 0;
  announce(page.title);
}
function go(id, intent) {
  S.intent = intent || null;
  if (location.hash === '#/' + id) route(); else location.hash = '#/' + id;
}

// ---------------------------------------------------------------- command palette
function openPalette() {
  const root = document.getElementById('palette');
  const prevFocus = document.activeElement;
  const cmds = [
    ...PAGES.map((p) => ({ group: 'Go to', label: p.title, run: () => go(p.id) })),
    { group: 'Action', label: 'Run current page', run: () => current && current.run && current.run() },
    { group: 'Action', label: 'Load demo backtest and run', run: () => go('backtest', { config: S.catalog.demos.backtests.trend, run: true }) },
    { group: 'Action', label: 'Simulate demo order book', run: () => go('book', { config: S.catalog.demos.book, run: true }) },
    { group: 'Action', label: 'Train an RL agent (demo)', run: () => go('rl', { config: S.catalog.demos.rl, run: true }) },
  ];
  let items = cmds, sel = 0;
  const input = h('input', { type: 'text', placeholder: 'Type a command or page\u2026', role: 'combobox', 'aria-expanded': 'true', 'aria-controls': 'pal-list', 'aria-label': 'Command palette', autocomplete: 'off', spellcheck: 'false' });
  const list = h('ul', { id: 'pal-list', role: 'listbox' });
  const close = () => { root.hidden = true; root.replaceChildren(); if (prevFocus && prevFocus.focus) prevFocus.focus(); };
  const exec = (cmd) => { close(); cmd.run(); };
  const draw = () => {
    list.replaceChildren(...(items.length ? items.map((c, i) => h('li', { role: 'option', id: 'pal-' + i, 'aria-selected': String(i === sel), onclick: () => exec(c), onmousemove: () => { if (sel !== i) { sel = i; draw(); } } },
      h('span', { class: 'g', text: c.group }), c.label)) : [h('li', { class: 'none', text: 'No matches' })]));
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
  root.replaceChildren(h('div', { class: 'pal', role: 'dialog', 'aria-modal': 'true', 'aria-label': 'Command palette' }, input, list));
  root.hidden = false;
  draw();
  input.focus();
}

// ---------------------------------------------------------------- boot
function buildNav() {
  const nav = document.getElementById('nav');
  nav.append(h('div', { class: 'brand' }, h('i'), 'VietQuant'),
    ...PAGES.map((p) => h('a', { class: 'nav-item', href: '#/' + p.id, 'data-id': p.id }, icon(p.id), p.title)),
    h('div', { class: 'nav-spacer' }),
    h('div', { class: 'nav-foot' },
      h('button', { class: 'btn small', type: 'button', onclick: openPalette }, 'Command palette', h('kbd', { text: MOD + ' K' })),
      h('span', { id: 'ver', text: 'local \u00b7 offline' })));
}
document.addEventListener('keydown', (e) => {
  const mod = e.metaKey || e.ctrlKey;
  if (mod && e.key.toLowerCase() === 'k') { e.preventDefault(); if (document.getElementById('palette').hidden) openPalette(); }
  else if (mod && e.key === 'Enter') { e.preventDefault(); if (current && current.run && document.getElementById('palette').hidden) current.run(); }
});
window.addEventListener('hashchange', route);

async function init() {
  buildNav();
  try {
    S.catalog = await apiJson('/api/catalog');
    document.getElementById('ver').textContent = 'v' + S.catalog.version + ' \u00b7 local';
    refreshFiles().catch(() => {});
  } catch (err) {
    document.getElementById('main').append(h('div', { class: 'vq-error', text: err.message }));
    toast(err.message);
    return;
  }
  route();
}
init();
})();
