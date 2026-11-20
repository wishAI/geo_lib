const ENGINES = ['nfp', 'opennest', 'spyrrow'];
const NAMES = {nfp: 'Our solver', opennest: 'OpenNest', spyrrow: 'Sparrow'};
const PALETTE = ['#268878', '#d4834e', '#8d80b4', '#5f87b2', '#b59b4c', '#b77588', '#71a393'];
const STATUS = {valid: 'Validated', unsupported: 'Unsupported', timeout: 'Timed out', strip_exceeds_board: 'Strip exceeds board', error: 'Error', missing: 'Awaiting run'};
const gui = 'algorithms/widget_nesting_2d/gui/';
const artifact = path => '/api/artifact?path=' + encodeURIComponent(path);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
const format = value => Number.isFinite(value) ? value.toLocaleString('en', {maximumFractionDigits: 2}) : '—';
const percent = value => Number.isFinite(value) ? format(100 * value) + '%' : '—';
export function comparisonSeconds(pieces, policy) {
  return Math.min(policy.maxSeconds, Math.max(1, Math.ceil(pieces / policy.piecesPerBlock)) * policy.secondsPerBlock);
}
export function methodsToUpdate(rows, seconds) {
  return ENGINES.filter(engine => engine === 'nfp' || !rows[engine] || rows[engine].missing ||
    rows[engine].status === 'timeout' || rows[engine].matched_seconds !== seconds);
}
export function comparisonOutcome(runId, methods, rows, loadedLayouts) {
  if (methods.some(engine => rows?.[engine]?.run !== runId)) {
    return 'Run finished, but its results are missing from the comparison. See Settings & history.';
  }
  const unavailable = methods.filter(engine => rows[engine].missing || rows[engine].status !== 'valid');
  if (unavailable.length) {
    return unavailable.map(engine => NAMES[engine] + ' · ' +
      (rows[engine].missing ? 'Layout missing' : STATUS[rows[engine].status] || rows[engine].status)).join(', ');
  }
  if (loadedLayouts && methods.some(engine => !loadedLayouts.has(engine))) {
    return 'Run finished, but the layout could not be displayed.';
  }
  return methods.map(engine => NAMES[engine]).join(', ') + ' updated.';
}
const typeCount = n => format(n) + (n === 1 ? ' type' : ' types');
const title = id => (id.charAt(0).toUpperCase() + id.slice(1)).replaceAll('_', ' ');
const color = id => PALETTE[[...String(id)].reduce((a, c) => a * 31 + c.charCodeAt(0) >>> 0, 0) % PALETTE.length];
const outline = polygon => [polygon.shell, ...(polygon.holes || [])].map(ring => 'M' + ring.map(p => p.join(',')).join('L') + 'Z').join('');
function viewBox(polygon) {
  const xs = polygon.shell.map(p => p[0]), ys = polygon.shell.map(p => p[1]);
  const x = Math.min(...xs), y = Math.min(...ys), w = Math.max(...xs) - x, h = Math.max(...ys) - y;
  const pad = Math.max(w, h) * 0.045 || 1;
  return [x - pad, y - pad, w + pad * 2, h + pad * 2].join(' ');
}

function boardLayout(board, solution, units, interactive = false) {
  const placements = solution.placements.filter(p => p.board_id === board.id);
  return `<figure><svg viewBox="${viewBox(board.polygon)}" role="img" aria-label="${esc(board.id)} with ${placements.length} placed widgets">
    <path d="${outline(board.polygon)}" fill="#eee9dc" stroke="#8f998d" fill-rule="evenodd" vector-effect="non-scaling-stroke"/>
    ${placements.map((p, i) => `<path ${interactive ? `data-placement="${i}"` : ''} d="${outline(p.polygon)}" fill="${color(p.widget_id)}" fill-rule="evenodd" stroke="#284d46" stroke-width=".6" vector-effect="non-scaling-stroke"><title>${esc(p.item_instance_id)} · ${format(p.rotation_degrees)}°</title></path>`).join('')}
    </svg><figcaption>${esc(board.id)} · ${esc(units)}</figcaption></figure>`;
}

function inspectResult(dialog, engine, row, problem, solution) {
  const find = selector => dialog.querySelector(selector);
  const work = find('[data-inspect-body]');
  const validated = row?.status === 'valid' && solution;
  find('strong').textContent = NAMES[engine] + ' · ' + title(dialog.dataset.case);
  work.innerHTML = `<div class="nc-inspect-tools"><span>${esc(STATUS[row?.status] || row?.status || 'Awaiting run')}</span>
    ${validated ? `<label>Board <select data-board>${problem.boards.map((b, i) => `<option value="${i}">${esc(b.id)}</option>`).join('')}</select></label>
    <div class="nc-zoom"><button data-minus aria-label="Zoom out">−</button><output>100%</output><button data-plus aria-label="Zoom in">+</button><button data-fit>Fit</button></div>` : ''}</div>
    <div class="nc-large-plot"></div><footer data-part-info></footer>`;
  const canvas = find('.nc-large-plot'), info = find('[data-part-info]');
  if (!validated) {
    canvas.textContent = row?.reason || (row?.missing ? 'The recorded layout is missing.' : 'No placement layout is available for this result.');
    info.textContent = engine === 'spyrrow' ? 'Sparrow tests whether all pieces fit on a single strip.' : NAMES[engine];
    return;
  }
  function showBoard() {
    const board = problem.boards[Number(find('[data-board]').value)];
    canvas.innerHTML = boardLayout(board, solution, problem.units || '', true);
    const svg = canvas.querySelector('svg'), base = svg.viewBox.baseVal;
    const home = [base.x, base.y, base.width, base.height];
    const hint = 'Select a widget for its placement · Drag to pan';
    const placements = solution.placements.filter(p => p.board_id === board.id);
    info.textContent = hint;
    svg.setAttribute('tabindex', '0');
    const point = event => new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
    function zoom(scale, center) {
      const w = Math.max(home[2] / 20, Math.min(home[2] * 2, base.width * scale));
      const ratio = w / base.width;
      const x = center?.x ?? base.x + base.width / 2, y = center?.y ?? base.y + base.height / 2;
      svg.setAttribute('viewBox', [x + (base.x - x) * ratio, y + (base.y - y) * ratio, w, base.height * ratio].join(' '));
      find('output').textContent = Math.round(100 * home[2] / w) + '%';
    }
    find('[data-plus]').onclick = () => zoom(1 / 1.4);
    find('[data-minus]').onclick = () => zoom(1.4);
    find('[data-fit]').onclick = () => { svg.setAttribute('viewBox', home.join(' ')); find('output').textContent = '100%'; };
    find('output').textContent = '100%';
    svg.onwheel = event => { event.preventDefault(); zoom(event.deltaY < 0 ? .85 : 1.18, point(event)); };
    let drag;
    svg.onpointerdown = event => { if (event.button !== 0) return;
      drag = {point:point(event), x:event.clientX, y:event.clientY, part:event.target.dataset.placement};
      svg.setPointerCapture(event.pointerId);
    };
    svg.onpointermove = event => {
      if (!drag) return;
      const now = point(event);
      svg.setAttribute('viewBox', [base.x + drag.point.x - now.x, base.y + drag.point.y - now.y, base.width, base.height].join(' '));
    };
    svg.onpointerup = event => {
      if (drag && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5) {
        const part = placements[drag.part];
        canvas.querySelector('.nc-picked')?.classList.remove('nc-picked');
        if (part) canvas.querySelector(`[data-placement="${drag.part}"]`).classList.add('nc-picked');
        info.textContent = part ? `${part.item_instance_id} · ${part.widget_id} · Rotation ${format(part.rotation_degrees)}° · Centroid ${part.centroid?.map(format).join(', ')}` : hint;
      }
      drag = null;
    };
    svg.onpointercancel = () => { drag = null; };
    svg.onkeydown = e => {
      const shifts = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1]};
      if (!shifts[e.key]) return;
      e.preventDefault(); const [dx, dy] = shifts[e.key];
      svg.setAttribute('viewBox', [base.x + dx * base.width / 10, base.y + dy * base.height / 10, base.width, base.height].join(' '));
    };
  }
  showBoard();
  find('[data-board]').onchange = showBoard;
}

export function mount(root, context) {
  const {sandbox, api} = context;
  const example = sandbox.examples.find(e => e.id === 'case_comparison');
  const cases = example.parameters.find(p => p.id === 'case').choices;
  const cache = new Map();
  function geometry(caseId, method, row) {
    const url = '/api/nesting/geometry?' + new URLSearchParams({case:caseId, method, ...(row?.run ? {run:row.run} : {})});
    if (!cache.has(url)) {
      if (cache.size >= 12) cache.delete(cache.keys().next().value);
      cache.set(url, api(url).catch(error => { cache.delete(url); throw error; }));
    }
    return cache.get(url);
  }
  let id = localStorage.getItem('nesting-comparison-case');
  if (!cases.includes(id)) id = example.parameters[0].default;
  let index, problem, page = 0, columns = 1, serial = 0, destroyed = false, historyView;
  let activeJob, submitting = false, polling = false, timer, mobileEngine = 'nfp';
  const summaries = new Map();
  let layouts = new Map();
  root.innerHTML = `<div class="nc">
    <div class="nc-body"><aside class="nc-sidebar"><header><h2>Nesting cases</h2><span>${cases.length}</span></header>
    <input data-search type="search" placeholder="Find a case…" aria-label="Find a case"><nav data-list aria-label="Nesting cases"></nav></aside>
    <section class="nc-work"><header class="nc-case-head"><div><h1 data-title></h1><select data-case-picker aria-label="Comparison case">${cases.map(c => `<option value="${esc(c)}">${esc(title(c))}</option>`).join('')}</select>
    <p>Free rotation · Seed 42<span data-budget></span></p></div><div class="nc-actions"><button data-history>Settings &amp; history</button><button data-comparison disabled>Update comparison</button><button class="nc-primary" data-update disabled>Update our solver</button></div></header>
    <section class="nc-stock"><header><h3>Input widgets</h3><span data-count></span><input data-widget-search type="search" aria-label="Find input widget" placeholder="Find widget…" hidden><div class="nc-pages"><button data-prev aria-label="Previous widgets">‹</button><span data-page></span><button data-next aria-label="Next widgets">›</button></div></header><div class="nc-widgets" data-widgets></div></section>
    <div class="nc-method-tabs" aria-label="Displayed layout">${ENGINES.map(e => `<button data-tab="${e}">${NAMES[e]}</button>`).join('')}</div>
    <div class="nc-methods" data-methods></div><footer class="nc-status"><span data-status role="status"></span><button data-retry hidden>Run missing methods</button></footer>
    </section></div><dialog class="nc-dialog"><header><strong data-dialog-title></strong><button data-close>Close</button></header><div data-dialog-body></div></dialog>
    <dialog class="nc-inspector" aria-labelledby="nc-result-title"><header><strong id="nc-result-title"></strong><button data-inspect-close>Close</button></header><div data-inspect-body></div></dialog></div>`;
  const q = s => root.querySelector(s);
  const dialog = q('dialog');
  function status(message) { q('[data-status]').textContent = message; }
  function caseList() {
    const search = q('[data-search]').value.trim().toLowerCase().replaceAll('_', ' ');
    q('[data-list]').innerHTML = cases.filter(c => title(c).toLowerCase().includes(search)).map(c =>
      {
        const summary = summaries.get(c);
        const pieces = summary?.pieces ?? index?.get(c)?.nfp?.requested_count;
        const counts = summary ? `${typeCount(summary.types)} · ${format(pieces)} pcs · ${summary.boards} ${summary.boards === 1 ? 'board' : 'boards'}` : Number.isFinite(pieces) ? format(pieces) + ' pieces' : '';
        const shapes = (summary?.samples || []).map(w => `<svg viewBox="${viewBox(w.polygon)}" aria-hidden="true"><path d="${outline(w.polygon)}" fill="${color(w.id)}" fill-rule="evenodd"/></svg>`).join('');
        return `<button data-id="${esc(c)}" aria-current="${c === id}"><strong>${esc(title(c))}</strong><small>${esc(counts)}</small><span class="nc-mini">${shapes}</span></button>`;
      }).join('') || '<p>No matching cases.</p>';
  }
  function inventory() {
    const all = problem?.widgets || [];
    const search = q('[data-widget-search]');
    search.hidden = all.length < 12;
    const needle = search.hidden ? '' : search.value.trim().toLowerCase();
    const widgets = needle ? all.filter(w => w.id.toLowerCase().includes(needle)) : all;
    const pages = Math.max(1, Math.ceil(widgets.length / columns));
    page = Math.min(page, pages - 1);
    const pieces = all.reduce((n, w) => n + (w.quantity ?? 1), 0);
    q('[data-count]').textContent = problem ? `${typeCount(all.length)} · ${format(pieces)} pieces` : '';
    q('[data-budget]').textContent = problem ? ` · ${comparisonSeconds(pieces, sandbox.workspace.comparisonBudget)} s search per solver · ${sandbox.workspace.comparisonBudget.wallSeconds} s total limit` : '';
    q('[data-page]').textContent = pages > 1 ? `${page + 1} / ${pages}` : '';
    q('.nc-pages').hidden = pages <= 1;
    q('[data-prev]').disabled = !page;
    q('[data-next]').disabled = page + 1 >= pages;
    q('[data-widgets]').style.setProperty('--columns', columns);
    q('[data-widgets]').innerHTML = widgets.slice(page * columns, (page + 1) * columns).map(w =>
      `<div class="nc-widget" title="${esc(w.id)} × ${w.quantity ?? 1}"><svg viewBox="${viewBox(w.polygon)}" aria-hidden="true"><path d="${outline(w.polygon)}" fill="${color(w.id)}" fill-rule="evenodd"/></svg>
      <div><span>${esc(w.id)}</span><b>× ${format(w.quantity ?? 1)}</b></div></div>`).join('') || (problem ? 'No matching widgets' : 'Loading widgets…');
  }
  const resize = new ResizeObserver(([entry]) => {
    const next = Math.max(1, Math.floor(entry.contentRect.width / 126));
    if (next !== columns) { page = Math.floor(page * columns / next); columns = next; inventory(); }
  });
  resize.observe(q('[data-widgets]'));
  function tabs() {
    for (const e of ENGINES) {
      q(`[data-tab="${e}"]`).setAttribute('aria-pressed', String(mobileEngine === e));
      q(`[data-engine="${e}"]`)?.classList.toggle('nc-shown', e === mobileEngine);
    }
  }
  function missing() {
    const rows = index?.get(id) || {};
    return ENGINES.filter(e => !rows[e] || rows[e].missing);
  }
  function buttons() {
    const busy = !index || !problem || submitting || Boolean(activeJob);
    q('[data-update]').disabled = busy;
    q('[data-comparison]').disabled = busy;
    q('[data-retry]').hidden = !index || !problem || !missing().length || submitting || Boolean(activeJob);
  }
  function card(engine, row) {
    const state = !row || row.missing ? 'missing' : row.status;
    const time = row?.tested ? new Date(row.tested) : null;
    const version = row?.version || row?.source_sha256?.['solver.py'];
    return `<article class="nc-card" data-engine="${engine}" data-run="${esc(row?.run)}"><header><h3>${NAMES[engine]}</h3><span class="nc-outcome" data-valid="${state === 'valid'}">${esc(STATUS[state] || state)}</span><button data-inspect="${engine}" aria-label="Inspect ${NAMES[engine]} result">Inspect <span aria-hidden="true">↗</span></button></header>
      <div class="nc-plot" data-plot="${engine}">${state === 'valid' ? 'Loading layout…' : `<p>${esc(state === 'missing' ? 'Layout pending' : row.reason || STATUS[state] || state)}</p>`}</div>
      <dl><div><dt>Placed</dt><dd>${Number.isFinite(row?.placed_count) ? format(row.placed_count) + ' / ' + format(row.requested_count) : '—'}</dd></div>
      <div><dt>Area fitted</dt><dd>${percent(row?.score?.placed_ratio_vs_requested)}</dd></div>
      <div><dt title="Area of the largest scored empty rectangle">Largest remainder</dt><dd>${format(row?.score?.max_rest_rectangle_area)}</dd></div><div><dt>Solve time${Number.isFinite(row?.matched_seconds) ? ` · ${format(row.matched_seconds)} s budget` : ''}</dt><dd>${Number.isFinite(row?.solve_seconds) ? format(row.solve_seconds) + ' s' : '—'}</dd></div></dl>
      <footer>${engine === 'nfp' ? `<span title="${esc(version)}">Version <code>${esc(version?.slice(0, 10) || 'unrecorded')}</code></span><span>Tested ${time ? esc(time.toLocaleString(undefined,{year:'numeric',month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'})) : '· date unrecorded'}</span>` : engine === 'spyrrow' ? 'All-items strip feasibility' : 'Free rotation sampled every 5°'}</footer></article>`;
  }
  async function showCase(next, changes) {
    const token = ++serial;
    const engines = changes ?? ENGINES;
    if (!changes) {
      if (next !== id) { page = 0; q('[data-widget-search]').value = ''; }
      id = next; problem = null; layouts = new Map();
      localStorage.setItem('nesting-comparison-case', id);
      q('[data-title]').textContent = title(id);
      q('[data-case-picker]').value = id;
      caseList(); inventory(); buttons();
    }
    const rows = index?.get(id) || {};
    if (changes) {
      for (const engine of changes) {
        layouts.delete(engine);
        q(`[data-engine="${engine}"]`).outerHTML = card(engine, rows[engine]);
      }
    } else {
      q('[data-methods]').innerHTML = ENGINES.map(e => card(e, rows[e])).join('');
    }
    tabs();
    if (!index) return;
    try {
      const selectedCase = id;
      const assets = new Map(engines.filter(e => rows[e]?.status === 'valid' && !rows[e].missing)
        .map(e => [e, geometry(id, e, rows[e]).then(solution => ({solution}), error => ({error}))]));
      const data = problem || await geometry(selectedCase, 'input');
      if (destroyed || token !== serial) return;
      if (!problem) { problem = data; inventory(); buttons(); }
      if (!activeJob) status('');
      await Promise.all(engines.map(async engine => {
        const row = rows[engine];
        if (!row || row.status !== 'valid' || row.missing) return;
        const el = q(`[data-plot="${engine}"]`);
        try {
          const {solution, error} = await assets.get(engine);
          if (error) throw error;
          if (destroyed || token !== serial) return;
          layouts.set(engine, solution);
          el.innerHTML = data.boards.map(b => boardLayout(b, solution, data.units || '')).join('');
        } catch (error) { if (token === serial) el.textContent = error.message; }
      }));
      if (!destroyed && token === serial) {
        root.dataset.comparisonReadyMs = String(Math.round(performance.now()));
      }
    } catch (error) { if (!destroyed && token === serial) status(error.message); }
  }
  async function reload() {
    const payload = await api('/api/nesting/cases');
    if (destroyed) return;
    const oldRows = index?.get(id);
    const canPatch = problem && oldRows && ENGINES.every(engine =>
      oldRows[engine]?.status !== 'valid' || oldRows[engine].missing || layouts.has(engine));
    index = new Map(Object.entries(payload).map(([key, entry]) => [key, entry.methods]));
    for (const [key, entry] of Object.entries(payload)) if (entry.summary) summaries.set(key, entry.summary);
    for (const option of q('[data-case-picker]').options) {
      const summary = summaries.get(option.value);
      if (summary) option.textContent = title(option.value) + ' · ' + format(summary.pieces) + ' pcs';
    }
    const changes = canPatch ? ENGINES.filter(engine =>
      JSON.stringify(oldRows[engine]) !== JSON.stringify(index.get(id)?.[engine])) : undefined;
    const showing = showCase(id, changes);
    if (!oldRows) q('[data-list] [aria-current=true]')?.scrollIntoView({block:'nearest'});
    await showing;
  }
  async function launch(methods) {
    if (!methods.length || submitting || activeJob) return;
    const selected = id;
    submitting = true; buttons();
    status('Starting ' + methods.map(e => NAMES[e]).join(', ') + '…');
    try {
      activeJob = await api('/api/jobs', {method:'POST', body:JSON.stringify({sandbox:sandbox.id,
        example:example.id, target:'local', parameters:{case:selected, methods:methods.join(',')}})});
      if (!destroyed) await refresh();
    } catch (error) { if (!destroyed) status(error.message); }
    finally { submitting = false; if (!destroyed) buttons(); }
  }
  async function refresh() {
    if (destroyed || polling) return;
    polling = true; clearTimeout(timer);
    try {
      const watched = activeJob;
      const running = j => ['queued','running','cancelling'].includes(j.status);
      const job = watched ? await api('/api/jobs/' + watched.id) :
        (await api('/api/jobs')).jobs.find(j => j.sandbox === sandbox.id && running(j));
      if (destroyed || watched !== activeJob) return;
      const active = job && running(job) ? job : null;
      const finished = job && !active ? job : null;
      activeJob = active;
      if (finished) {
        await reload();
        if (destroyed) return;
        if (finished.status !== 'succeeded') {
          status(`Run ${finished.status}. See Settings & history for the log.`);
        } else if (finished.example === example.id) {
          const input = finished.command[finished.command.indexOf('--input') + 1];
          const caseId = input.split('/').at(-2);
          const methods = finished.command[finished.command.indexOf('--algorithms') + 1].split(',');
          const message = comparisonOutcome(finished.id, methods, index.get(caseId), caseId === id ? layouts : null);
          status(caseId === id ? message : title(caseId) + ' · ' + message);
        }
      }
      if (active) {
        const progress = active.comparisonProgress;
        if (progress) {
          const rows = index?.get(progress.case);
          if (progress.completed.some(e => rows?.[e]?.run !== active.id)) await reload();
          if (destroyed) return;
          const pending = progress.methods.filter(e => !progress.completed.includes(e));
          const phase = pending.length ? 'Running ' + pending.map(e => NAMES[e]).join(', ') : 'Finishing';
          status(`${title(progress.case)} · ${phase} · ${progress.completed.length}/${progress.methods.length} finished` +
            (progress.wallSeconds ? ` · ${progress.wallSeconds} s total limit` : ''));
        } else {
          const input = active.command?.[active.command.indexOf('--input') + 1];
          status(`Running · ${input?.endsWith('/problem.json') ? title(input.split('/').at(-2)) : 'nesting job'}`);
        }
      }
      buttons();
    } catch (error) { if (!destroyed) status(error.message); }
    finally { polling = false; if (activeJob && !destroyed) timer = setTimeout(refresh, 500); }
  }

  q('[data-list]').onclick = e => { const b = e.target.closest('[data-id]'); if (b) void showCase(b.dataset.id); };
  q('[data-search]').oninput = caseList;
  q('[data-widget-search]').oninput = () => { page = 0; inventory(); };
  q('[data-case-picker]').onchange = e => void showCase(e.target.value);
  q('[data-prev]').onclick = () => { page--; inventory(); };
  q('[data-next]').onclick = () => { page++; inventory(); };
  q('[data-update]').onclick = () => void launch(['nfp']);
  q('[data-comparison]').onclick = () => {
    const pieces = problem.widgets.reduce((n, w) => n + (w.quantity ?? 1), 0);
    void launch(methodsToUpdate(index.get(id) || {}, comparisonSeconds(pieces, sandbox.workspace.comparisonBudget)));
  };
  q('[data-retry]').onclick = () => void launch(missing());
  for (const b of root.querySelectorAll('[data-tab]')) b.onclick = () => { mobileEngine = b.dataset.tab; tabs(); };
  const inspector = q('.nc-inspector');
  const handle = inspector.querySelector('header');
  let grab, inspection = 0;
  handle.onpointerdown = event => {
    if (event.target.closest('button') || event.button !== 0 || matchMedia('(max-width:640px)').matches) return;
    const rect = inspector.getBoundingClientRect();
    grab = {x:event.clientX - rect.left, y:event.clientY - rect.top};
    handle.setPointerCapture(event.pointerId);
  };
  handle.onpointermove = event => {
    if (!grab) return;
    inspector.style.margin = '0';
    inspector.style.left = Math.max(0, Math.min(innerWidth - inspector.offsetWidth, event.clientX - grab.x)) + 'px';
    inspector.style.top = Math.max(0, Math.min(innerHeight - inspector.offsetHeight, event.clientY - grab.y)) + 'px';
  };
  handle.onlostpointercapture = () => { grab = null; };
  q('[data-methods]').onclick = async event => {
    const button = event.target.closest('[data-inspect]');
    if (!button) return;
    const engine = button.dataset.inspect, caseId = id, row = index?.get(id)?.[engine], token = ++inspection;
    inspector.dataset.case = id; inspector.showModal();
    inspector.querySelector('strong').textContent = NAMES[engine] + ' · ' + title(id);
    inspector.querySelector('[data-inspect-body]').textContent = 'Loading result…';
    try {
      const solution = layouts.get(engine) || (row?.status === 'valid' && !row.missing && await geometry(caseId, engine, row));
      const data = solution && await geometry(caseId, 'input');
      if (!destroyed && inspector.open && token === inspection) inspectResult(inspector, engine, row, data, solution);
    } catch (error) { if (inspector.open && token === inspection) inspector.querySelector('[data-inspect-body]').textContent = error.message; }
  };
  q('[data-inspect-close]').onclick = () => inspector.close();
  inspector.onclose = () => {
    if (inspector.open) return;
    inspection++;
    inspector.querySelector('[data-inspect-body]').replaceChildren();
    inspector.removeAttribute('style');
  };
  q('[data-close]').onclick = () => dialog.close();
  dialog.onclose = () => { historyView?.destroy(); historyView = null; q('[data-dialog-body]').replaceChildren(); void refresh(); };
  q('[data-history]').onclick = async () => {
    dialog.showModal(); q('[data-dialog-title]').textContent = 'Run settings & history';
    const body = q('[data-dialog-body]'); body.textContent = 'Loading history…';
    try {
      const module = await import(artifact(gui + 'workspace.js'));
      if (!destroyed && dialog.open) historyView = module.mount(body, context);
    } catch (error) { body.textContent = error.message; }
  };
  root.dataset.controlsReadyMs = String(Math.round(performance.now()));
  void showCase(id);
  void Promise.all([refresh(), reload()]).catch(error => { if (!destroyed) status(error.message); });
  return {refresh, reload, destroy() { destroyed = true; serial++; clearTimeout(timer); resize.disconnect(); historyView?.destroy(); }};
}
