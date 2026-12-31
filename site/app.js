'use strict';

const root = document.documentElement;
const themeButtons = document.querySelectorAll('[data-mode]');
function setTheme(mode) {
  root.dataset.theme = mode === 'light' ? 'light' : 'dark';
  for (const button of themeButtons) {
    button.setAttribute('aria-pressed', button.dataset.mode === root.dataset.theme);
  }
}

let savedTheme;
try { savedTheme = localStorage.getItem('selkie-theme'); } catch {}
setTheme(savedTheme);
document.querySelector('.themes').hidden = false;
for (const button of themeButtons) {
  button.addEventListener('click', () => {
    setTheme(button.dataset.mode);
    try { localStorage.setItem('selkie-theme', root.dataset.theme); } catch {}
  });
}
window.addEventListener('storage', event => {
  if (event.key === 'selkie-theme') setTheme(event.newValue);
});

const menu = document.querySelector('.menu');
const nav = document.getElementById('navigation');
menu.hidden = false;
function closeMenu() {
  menu.setAttribute('aria-expanded', 'false');
}
menu.addEventListener('click', () => {
  if (menu.getAttribute('aria-expanded') === 'true') {
    closeMenu();
  } else {
    menu.setAttribute('aria-expanded', 'true');
    nav.querySelector('a').focus();
  }
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !event.defaultPrevented && menu.getAttribute('aria-expanded') === 'true') {
    closeMenu();
    menu.focus();
  }
});
for (const type of ['click', 'focusin']) {
  document.addEventListener(type, event => {
    if (!event.target.closest('.bar')) closeMenu();
  });
}
nav.addEventListener('click', closeMenu);
matchMedia('(max-width: 940px)').addEventListener('change', closeMenu);

const currentPage = location.pathname.split('/').pop() || 'index.html';
for (const link of document.querySelectorAll('.bar a')) {
  if (link.getAttribute('href') === currentPage) link.setAttribute('aria-current', 'page');
}

function selectCode(code) {
  const selection = window.getSelection();
  const range = document.createRange();
  range.selectNodeContents(code);
  selection.removeAllRanges();
  selection.addRange(range);
  return selection;
}

for (const button of document.querySelectorAll('.copy')) {
  button.hidden = false;
  const label = button.querySelector('span');
  const code = button.closest('.snippet').querySelector('code');
  let timer;
  button.addEventListener('click', async () => {
    let copied = false;
    try {
      await navigator.clipboard.writeText(code.textContent);
      copied = true;
    } catch {
      // Local files and insecure contexts may lack Clipboard API access.
      const selection = selectCode(code);
      try { copied = document.execCommand('copy'); } catch {}
      if (copied) selection.removeAllRanges();
    }
    button.classList.toggle('done', copied);
    label.textContent = copied ? 'Copied' : 'Selected for copying';
    clearTimeout(timer);
    timer = setTimeout(() => {
      label.textContent = 'Copy';
      button.classList.remove('done');
    }, 2200);
  });
}

if ('IntersectionObserver' in window) {
  if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const reveal = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add('arrive');
        reveal.unobserve(entry.target);
      }
    });
    document.querySelectorAll('[data-reveal]').forEach(section => {
      if (section.getBoundingClientRect().top > window.innerHeight) reveal.observe(section);
    });
  }
  const contents = document.querySelectorAll('.toc a');
  if (contents.length) {
    const tracker = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        for (const link of contents) {
          if (link.hash === '#' + entry.target.id) link.setAttribute('aria-current', 'location');
          else link.removeAttribute('aria-current');
        }
      }
    }, { rootMargin: '-15% 0px -65%' });
    contents.forEach(link => tracker.observe(document.getElementById(link.hash.slice(1))));
  }
}

// Keep text labels in the document. The SVGs encode magnitude on a local linear scale.
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function choices(container, options, selected, onSelect) {
  const buttons = options.map(([key, label]) => {
    const button = element('button', '', label);
    button.type = 'button';
    button.addEventListener('click', () => choose(key));
    container.append(button);
    return button;
  });
  function choose(key) {
    buttons.forEach((button, i) => button.setAttribute('aria-pressed', options[i][0] === key));
    onSelect(key);
  }
  choose(selected);
}

const rate = n => n.toFixed(1) + ' tok/s';
const result = row => [row.value, row.speedup, row.detail].filter(Boolean).join(' · ');
function receiptTable(group) {
  const table = element('table');
  table.append(element('caption', '', group.title));
  if (group.chart === 'throughput') {
    const header = table.createTHead().insertRow();
    for (const title of ['Model', 'Selkie', 'vLLM 0.32.1', 'Ratio']) {
      const cell = element('th', '', title);
      cell.scope = 'col';
      header.append(cell);
    }
  }
  const body = table.createTBody();
  for (const row of group.rows) {
    const tr = body.insertRow();
    const name = element('th', '', row.name);
    name.scope = 'row';
    tr.append(name);
    const values = group.chart === 'throughput'
      ? [rate(row.selkie), rate(row.vllm), row.speedup]
      : [result(row)];
    values.forEach(value => tr.append(element('td', '', value)));
  }
  return table;
}

function bar(label, value, maximum, tooltip, comparison = false) {
  const block = element('div', 'bar-row');
  block.tabIndex = 0;
  block.setAttribute('role', 'img');
  block.setAttribute('aria-label', label + ' · ' + tooltip);
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('aria-hidden', 'true');
  const bounds = value.split('–').map(number);
  let start = 0;
  for (const end of bounds) {
    const rect = document.createElementNS(ns, 'rect');
    rect.setAttribute('x', start / maximum * 100 + '%');
    rect.setAttribute('width', (end - start) / maximum * 100 + '%');
    rect.setAttribute('height', '100%');
    if (comparison) rect.setAttribute('class', 'compare');
    if (start) rect.setAttribute('class', 'range');
    svg.append(rect);
    start = end;
  }
  const tip = element('span', 'tip', tooltip);
  tip.setAttribute('aria-hidden', 'true');
  block.append(svg, element('b', '', value), tip);
  return block;
}

function number(value) {
  return parseFloat(value.replaceAll(',', ''));
}

function drawThroughput(plot, rows, mode) {
  plot.replaceChildren();
  const legend = element('p', 'legend');
  const paired = mode === 'rate';
  if (paired) legend.append(element('span', '', 'Selkie'), element('span', '', 'vLLM 0.32.1'));
  else legend.textContent = 'Selkie throughput divided by vLLM 0.32.1 throughput';
  plot.append(legend);
  const ceiling = Math.max(...rows.map(r => paired ? Math.max(r.selkie, r.vllm) : number(r.speedup)));
  for (const row of rows) {
    const equation = row.selkie.toFixed(1) + ' / ' + row.vllm.toFixed(1) + ' = ' + row.speedup;
    plot.append(element('p', 'bar-label', row.name));
    if (paired) {
      plot.append(bar(row.name, rate(row.selkie), ceiling, 'Selkie · ' + rate(row.selkie) + ' · ' + equation),
        bar(row.name, rate(row.vllm), ceiling, 'vLLM 0.32.1 · ' + rate(row.vllm), true));
    } else {
      plot.append(bar(row.name, row.speedup, ceiling, equation));
    }
  }
}

function chart(group) {
  const { rows, title, chart: kind } = group;
  const figure = element('figure', 'chart ' + kind);
  figure.append(element('figcaption', '', title));
  const first = rows[0];
  if (kind === 'throughput') {
    const modes = element('div', 'chart-mode');
    modes.setAttribute('role', 'group');
    modes.setAttribute('aria-label', 'Comparison metric');
    const plot = element('div');
    choices(modes, [['rate', 'Throughput'], ['ratio', 'Speedup']], 'rate',
      mode => drawThroughput(plot, rows, mode));
    figure.append(modes, plot);
  } else if (kind === 'latency') {
    const [before, after] = first.value.split(' → ');
    const maximum = number(before);
    figure.append(element('p', 'legend', 'Lower is faster · ' + first.detail),
      element('p', 'bar-label', 'Before'),
      bar(title, before + ' µs', maximum, first.value, true),
      element('p', 'bar-label', 'Zero-fence'),
      bar(title, after, maximum, first.value + ' · ' + first.detail));
  } else if (kind === 'bandwidth') {
    const maximum = number(first.port);
    figure.append(element('p', 'legend', first.detail),
      element('p', 'bar-label', first.name),
      bar(first.name, first.value, maximum, result(first)),
      element('p', 'bar-label', 'GPU port'),
      bar('GPU port', first.port, maximum, first.port, true));
  } else {
    const compute = kind === 'compute';
    const series = rows.filter(r => compute ? !r.value.endsWith('%') : r.speedup);
    const maximum = Math.max(...series.map(row =>
      number(compute ? row.value : row.speedup.split('–').pop())));
    if (series.some(r => r.speedup?.includes('–'))) {
      figure.append(element('p', 'legend', 'Lighter segments show the range between measured endpoints.'));
    }
    for (const row of rows) {
      if (series.includes(row)) {
        const value = compute ? row.value : row.speedup;
        const label = [row.name, row.detail, compute ? null : row.value].filter(Boolean).join(' · ');
        figure.append(element('p', 'bar-label', label), bar(row.name, value, maximum, result(row)));
      } else {
        const note = element('p', 'highlight', row.name);
        note.append(element('strong', '', row.value));
        figure.append(note);
      }
    }
  }
  return figure;
}

async function loadBenchmarks() {
  const status = document.getElementById('chart-status');
  const gallery = document.getElementById('chart-gallery');
  const filters = document.querySelector('.filters');
  const drawer = document.getElementById('raw-receipts');

  if (gallery) {
    const plates = Array.from(gallery.querySelectorAll('.chart-plate'));
    const options = [
      ['all', 'All'],
      ['amd', 'MI300X'],
      ['blackwell', 'B300 MIG'],
      ['ada', 'L4'],
      ['apple', 'M5 Ultra'],
      ['tpu', 'TPU v6e'],
    ];
    choices(filters, options, 'all', id => {
      plates.forEach(plate => {
        const tags = (plate.dataset.platform || '').split(/\s+/);
        plate.hidden = id !== 'all' && !tags.includes(id);
      });
    });
    filters.hidden = false;
    window.addEventListener('hashchange', checkPendingFlash);

    for (const btn of document.querySelectorAll('[data-open-receipt]')) {
      btn.addEventListener('click', () => {
        const card = document.getElementById('receipt-card-' + btn.dataset.openReceipt);
        if (drawer) drawer.open = true;
        if (card) {
          const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
          card.scrollIntoView({ behavior: reduced ? 'instant' : 'smooth', block: 'nearest' });
          flashElement(card);
        }
      });
    }

    if (location.protocol === 'file:') return;
    try {
      const response = await fetch('data/benchmarks.json');
      if (!response.ok) throw new Error('Receipt data unavailable');
      const { platforms, numcheck } = await response.json();
      for (const platform of platforms) {
        const card = document.getElementById('receipt-card-' + platform.id);
        if (!card) continue;
        const h3 = card.querySelector('h3');
        const spec = card.querySelector('.spec');
        const tables = card.querySelector('.tables');
        if (h3) h3.textContent = platform.hardware;
        if (spec) spec.textContent = platform.spec;
        if (tables) tables.replaceChildren(...platform.groups.map(receiptTable));
      }
      const primary = document.getElementById('numcheck-primary');
      if (primary && numcheck) {
        primary.replaceChildren(
          element('b', '', numcheck.value.replace(/\s+mutants killed$/i, '')),
          document.createTextNode(' mutants killed in ' + numcheck.detail),
        );
      }
    } catch {
      if (status) status.textContent = 'Live JSON sync unavailable; showing embedded verified receipts.';
    }
    return;
  }

  // Fallback for legacy section-per-platform markup.
  const sections = ['apple', 'amd', 'blackwell', 'ada'].map(id => document.getElementById(id)).filter(Boolean);
  const options = [['all', 'All'], ...sections.map(s => [s.id, s.dataset.platform])];
  choices(filters, options, 'all', id => {
    sections.forEach(section => { section.hidden = id !== 'all' && section.id !== id; });
  });
  filters.hidden = false;
  if (location.protocol === 'file:') {
    status.textContent = 'The tables are available offline. For interactive charts, serve this directory with python3 -m http.server and open the local HTTP address.';
    return;
  }
  try {
    const response = await fetch('data/benchmarks.json');
    if (!response.ok) throw new Error('Receipt data unavailable');
    const { platforms, numcheck } = await response.json();
    for (const platform of platforms) {
      const section = document.getElementById(platform.id);
      if (!section) continue;
      section.querySelector('h2').textContent = platform.hardware;
      section.querySelector('.spec').textContent = platform.spec;
      section.querySelector('.charts').replaceChildren(...platform.groups.filter(g => g.chart).map(chart));
      section.querySelector('.tables').replaceChildren(...platform.groups.map(receiptTable));
    }
    document.querySelector('.summary strong').textContent = numcheck.name;
    document.querySelector('.summary span').textContent = numcheck.value + ' in ' + numcheck.detail;
    const target = sections.find(section => '#' + section.id === location.hash);
    if (target) target.scrollIntoView({ behavior: 'instant' });
  } catch {
    status.textContent = 'Interactive charts could not load. All verified measurements are in the tables below.';
  }
}

if (document.getElementById('measurements')) loadBenchmarks();

// Client-side instant search across all 6 static pages (⌘K / Ctrl+K / /).
const SEARCH_SUGGESTIONS = ['selkie serve', 'numcheck', 'MI300X', 'NVFP4', 'ByteSpan', 'hw-detect'];
const QUICK_LINKS = [
  'docs.html#serve',
  'benchmarks.html#pareto',
  'benchmarks.html#amd',
  'benchmarks.html#apple',
  'architecture.html#scheduling',
  'docs.html#numcheck',
  'notes.html#apple10',
  'contributing.html#checklist',
];
const KIND_LABELS = {
  cli: 'CLI',
  benchmark: 'Benchmark',
  architecture: 'Architecture',
  pillar: 'Pillar',
  note: 'Note',
  docs: 'Docs',
  guide: 'Guide',
  page: 'Page',
};
const FLASH_KEY = 'selkie-search-flash';

function flashElement(target) {
  if (!target) return;
  target.classList.remove('search-flash');
  void target.offsetWidth;
  target.classList.add('search-flash');
  clearTimeout(target._flashTimer);
  target._flashTimer = setTimeout(() => target.classList.remove('search-flash'), 1700);
}

function showHiddenPlatformIfNeeded(target) {
  let node = target.closest('details');
  while (node) {
    node.open = true;
    node = node.parentElement ? node.parentElement.closest('details') : null;
  }
  const hiddenHost = target.closest('.platform[hidden], .chart-plate[hidden]');
  if (!hiddenHost) return;
  const allBtn = document.querySelector('.filters button');
  if (allBtn) allBtn.click();
}

function jumpToAnchor(hash, smooth = true) {
  if (!hash || hash === '#') return false;
  const id = decodeURIComponent(hash.slice(1));
  const target = document.getElementById(id);
  if (!target) return false;
  showHiddenPlatformIfNeeded(target);
  try { history.replaceState(null, '', '#' + encodeURIComponent(id)); } catch {}
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const scrollTarget = target.classList.contains('anchor-pin') ? target.parentElement : target;
  scrollTarget.scrollIntoView({ behavior: smooth && !reduced ? 'smooth' : 'instant', block: 'start' });
  flashElement(scrollTarget);
  return true;
}

function checkPendingFlash() {
  let pending;
  try {
    pending = sessionStorage.getItem(FLASH_KEY);
    if (pending) sessionStorage.removeItem(FLASH_KEY);
  } catch {}
  if (pending && pending === location.hash) {
    const target = document.getElementById(decodeURIComponent(pending.slice(1)));
    if (target) {
      showHiddenPlatformIfNeeded(target);
      const scrollTarget = target.classList.contains('anchor-pin') ? target.parentElement : target;
      scrollTarget.scrollIntoView({ behavior: 'instant', block: 'start' });
      flashElement(scrollTarget);
    }
  } else if (location.hash) {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (target) showHiddenPlatformIfNeeded(target);
  }
}

function normalizeText(value) {
  return (value || '').replace(/\s+/g, ' ').trim();
}

function buildLocalFallbackIndex() {
  const pageTitle = document.title.split('·')[0].trim() || currentPage;
  const nodes = document.querySelectorAll('main section[id], main article[id], main dt[id], main h3[id]');
  const entries = [];
  for (const node of nodes) {
    if (node.matches('.pareto-card')) {
      const title = node.querySelector('h2').textContent;
      const models = Array.from(node.querySelectorAll('[role="tab"]'), tab => tab.textContent);
      const url = currentPage + '#' + node.querySelector('.anchor-pin:not(#pareto)').id;
      entries.push({
        id: url, page: currentPage, url, title, kind: 'benchmark',
        section: pageTitle + ' › Pareto › ' + title,
        text: [title, node.querySelector('.spec').textContent, ...models].join(' · '),
      });
      continue;
    }
    const heading = node.matches('h3, dt')
      ? node
      : node.querySelector('h1, h2, h3');
    const title = normalizeText(heading ? heading.textContent : node.id);
    const body = node.matches('dt')
      ? normalizeText(node.nextElementSibling?.textContent)
      : normalizeText(node.textContent).slice(0, 320);
    const commands = Array.from(node.querySelectorAll('pre code, .syntax code'))
      .map(el => normalizeText(el.textContent))
      .filter(Boolean)
      .join(' ');
    entries.push({
      id: currentPage + '#' + node.id,
      page: currentPage,
      url: currentPage + '#' + node.id,
      title,
      section: pageTitle + ' › ' + title,
      kind: node.matches('dt') ? 'cli' : 'docs',
      commands,
      text: body,
    });
  }
  return entries;
}

function prepareEntries(entries) {
  return entries.map(entry => ({
    ...entry,
    titleL: (entry.title || '').toLowerCase(),
    sectionL: (entry.section || '').toLowerCase(),
    commandsL: (entry.commands || '').toLowerCase(),
    textL: (entry.text || '').toLowerCase(),
    haystackL: [entry.title, entry.section, entry.commands, entry.text].filter(Boolean).join(' ').toLowerCase(),
  }));
}

function mergeRanges(ranges) {
  if (!ranges.length) return [];
  ranges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const merged = [ranges[0].slice()];
  for (let i = 1; i < ranges.length; i++) {
    const last = merged[merged.length - 1];
    if (ranges[i][0] <= last[1]) last[1] = Math.max(last[1], ranges[i][1]);
    else merged.push(ranges[i].slice());
  }
  return merged;
}

function appendHighlighted(container, text, tokens) {
  if (!text) return;
  if (!tokens.length) {
    container.textContent = text;
    return;
  }
  const lower = text.toLowerCase();
  const ranges = [];
  for (const token of tokens) {
    if (token.length < 1) continue;
    let from = 0;
    while (from < lower.length) {
      const idx = lower.indexOf(token, from);
      if (idx === -1) break;
      ranges.push([idx, idx + token.length]);
      from = idx + token.length;
    }
  }
  if (!ranges.length) {
    container.textContent = text;
    return;
  }
  const merged = mergeRanges(ranges);
  let cursor = 0;
  for (const [start, end] of merged) {
    if (start > cursor) container.append(document.createTextNode(text.slice(cursor, start)));
    const mark = document.createElement('mark');
    mark.textContent = text.slice(start, end);
    container.append(mark);
    cursor = end;
  }
  if (cursor < text.length) container.append(document.createTextNode(text.slice(cursor)));
}

function snippetFor(text, tokens, maxLen = 148) {
  if (!text) return '';
  if (text.length <= maxLen || !tokens.length) {
    return text.length > maxLen ? text.slice(0, maxLen - 1).trimEnd() + '…' : text;
  }
  const lower = text.toLowerCase();
  let firstIdx = -1;
  for (const token of tokens) {
    const idx = lower.indexOf(token);
    if (idx !== -1 && (firstIdx === -1 || idx < firstIdx)) firstIdx = idx;
  }
  if (firstIdx === -1) return text.slice(0, maxLen - 1).trimEnd() + '…';
  const start = Math.max(0, firstIdx - 46);
  const end = Math.min(text.length, start + maxLen);
  const prefix = start > 0 ? '…' : '';
  const suffix = end < text.length ? '…' : '';
  return prefix + text.slice(start, end).trim() + suffix;
}

function hasWordBoundary(haystack, token) {
  let idx = haystack.indexOf(token);
  while (idx !== -1) {
    const before = idx === 0 ? ' ' : haystack[idx - 1];
    if (!/[a-z0-9]/.test(before)) return true;
    idx = haystack.indexOf(token, idx + 1);
  }
  return false;
}

function scoreEntry(entry, phrase, tokens, requireAll) {
  let matched = 0;
  let score = 0;
  for (const token of tokens) {
    let hit = false;
    if (entry.titleL.includes(token)) {
      hit = true;
      score += hasWordBoundary(entry.titleL, token) ? 44 : 26;
      if (entry.titleL.startsWith(token)) score += 10;
    }
    if (entry.commandsL && entry.commandsL.includes(token)) {
      hit = true;
      score += hasWordBoundary(entry.commandsL, token) ? 38 : 22;
    }
    if (entry.sectionL.includes(token)) {
      hit = true;
      score += hasWordBoundary(entry.sectionL, token) ? 24 : 13;
    }
    if (entry.textL.includes(token)) {
      hit = true;
      score += hasWordBoundary(entry.textL, token) ? 10 : 5;
    }
    if (hit) matched++;
  }
  if (requireAll && matched < tokens.length) return 0;
  if (!matched) return 0;
  if (phrase.length >= 2) {
    if (entry.titleL.includes(phrase)) score += 120;
    if (entry.commandsL && entry.commandsL.includes(phrase)) score += 95;
    if (entry.sectionL.includes(phrase)) score += 55;
    if (entry.textL.includes(phrase)) score += 28;
  }
  if (entry.page === currentPage) score += 6;
  if (entry.kind === 'cli' || entry.kind === 'benchmark') score += 3;
  score += matched * 4;
  return score;
}

function initSearch() {
  const trigger = document.querySelector('.search-trigger');
  if (!trigger) return;
  const isApple = /(Mac|iPhone|iPad|iPod)/i.test(navigator.platform || navigator.userAgent || '');
  const kbd = trigger.querySelector('.search-kbd');
  if (kbd) kbd.textContent = isApple ? '⌘K' : 'Ctrl K';
  trigger.hidden = false;

  const backdrop = element('div', 'search-backdrop');
  backdrop.hidden = true;
  backdrop.setAttribute('role', 'presentation');

  const dialog = element('div', 'search-dialog');
  dialog.setAttribute('role', 'dialog');
  dialog.setAttribute('aria-modal', 'true');
  dialog.setAttribute('aria-label', 'Search site');

  const head = element('div', 'search-head');
  const iconSvg = trigger.querySelector('.i-search').cloneNode(true);
  const input = element('input', 'search-input');
  input.type = 'search';
  input.placeholder = 'Search docs, benchmarks, CLI commands…';
  input.autocomplete = 'off';
  input.autocorrect = 'off';
  input.autocapitalize = 'off';
  input.spellcheck = false;
  input.setAttribute('aria-label', 'Search');
  input.setAttribute('aria-controls', 'search-results');
  input.setAttribute('aria-autocomplete', 'list');
  input.setAttribute('aria-expanded', 'true');

  const closeBtn = element('button', 'search-close');
  closeBtn.type = 'button';
  closeBtn.setAttribute('aria-label', 'Close search');
  closeBtn.append(element('kbd', '', 'Esc'));
  head.append(iconSvg, input, closeBtn);

  const meta = element('div', 'search-meta');
  meta.setAttribute('role', 'status');
  meta.setAttribute('aria-live', 'polite');

  const list = element('ul', 'search-results');
  list.id = 'search-results';
  list.setAttribute('role', 'listbox');
  list.setAttribute('aria-label', 'Search results');

  const foot = element('div', 'search-foot');
  foot.setAttribute('aria-hidden', 'true');
  for (const [keys, label] of [[['↑', '↓'], 'Navigate'], [['↵'], 'Open'], [['Esc'], 'Close']]) {
    const span = element('span');
    keys.forEach(k => span.append(element('kbd', '', k)));
    span.append(document.createTextNode(' ' + label));
    foot.append(span);
  }

  dialog.append(head, meta, list, foot);
  backdrop.append(dialog);
  document.body.append(backdrop);

  let index = null;
  let loadPromise = null;
  let offlineLocalOnly = false;
  let activeResults = [];
  let activeIndex = -1;
  let lastFocus = null;

  async function ensureIndex() {
    if (index) return index;
    if (loadPromise) return loadPromise;
    loadPromise = (async () => {
      if (location.protocol === 'file:') {
        offlineLocalOnly = true;
        index = prepareEntries(buildLocalFallbackIndex());
        return index;
      }
      try {
        const res = await fetch('data/search-index.json');
        if (!res.ok) throw new Error('Search index unavailable');
        const data = await res.json();
        index = prepareEntries(Array.isArray(data.entries) ? data.entries : []);
      } catch {
        offlineLocalOnly = true;
        index = prepareEntries(buildLocalFallbackIndex());
      }
      return index;
    })();
    return loadPromise;
  }

  function setActive(next) {
    const items = list.querySelectorAll('.search-item');
    if (!items.length) {
      activeIndex = -1;
      input.removeAttribute('aria-activedescendant');
      return;
    }
    const clamped = ((next % items.length) + items.length) % items.length;
    activeIndex = clamped;
    items.forEach((node, i) => {
      const selected = i === clamped;
      node.setAttribute('aria-selected', selected ? 'true' : 'false');
      if (selected) {
        input.setAttribute('aria-activedescendant', node.id);
        node.scrollIntoView({ block: 'nearest' });
      }
    });
  }

  function activateResult(entry) {
    if (!entry) return;
    const hashIdx = entry.url.indexOf('#');
    const page = hashIdx === -1 ? entry.url : entry.url.slice(0, hashIdx);
    const hash = hashIdx === -1 ? '' : entry.url.slice(hashIdx);
    if (page === currentPage && hash) {
      closeSearch(false);
      jumpToAnchor(hash, true);
      return;
    }
    if (hash) {
      try { sessionStorage.setItem(FLASH_KEY, hash); } catch {}
    }
    closeSearch(false);
    location.href = entry.url;
  }

  function renderEmpty(query) {
    const box = element('div', 'search-empty');
    const msg = element('p', '', 'No results for ');
    msg.append(element('strong', '', '“' + query + '”'));
    box.append(msg);
    const suggestions = element('div', 'search-suggestions');
    for (const term of SEARCH_SUGGESTIONS) {
      const btn = element('button', '', term);
      btn.type = 'button';
      btn.addEventListener('click', () => {
        input.value = term;
        renderResults();
        input.focus();
      });
      suggestions.append(btn);
    }
    box.append(suggestions);
    const li = element('li');
    li.append(box);
    list.replaceChildren(li);
  }

  function renderItems(items, tokens) {
    const frag = document.createDocumentFragment();
    items.forEach((entry, idx) => {
      const li = element('li', 'search-item');
      li.id = 'search-opt-' + idx;
      li.setAttribute('role', 'option');
      li.setAttribute('aria-selected', 'false');

      const top = element('div', 'search-item-top');
      const crumb = element('span', 'search-crumb', entry.section || entry.page);
      top.append(crumb);
      if (entry.page === currentPage) {
        top.append(element('span', 'search-badge here', 'This page'));
      }
      const kindLabel = KIND_LABELS[entry.kind];
      if (kindLabel) top.append(element('span', 'search-badge', kindLabel));

      const main = element('div', 'search-item-main');
      const title = element('span', 'search-title');
      appendHighlighted(title, entry.title, tokens);
      const enter = element('span', 'search-enter', '↵');
      enter.setAttribute('aria-hidden', 'true');
      main.append(title, enter);

      li.append(top, main);

      const cmdMatch = tokens.length && entry.commandsL && tokens.some(t => entry.commandsL.includes(t));
      const textMatch = tokens.length && entry.textL && tokens.some(t => entry.textL.includes(t));
      const useCmd = Boolean(cmdMatch && (!textMatch || tokens.some(t => entry.commandsL.includes(t) && !entry.titleL.includes(t))));
      const rawSnippet = useCmd
        ? snippetFor(entry.commands, tokens, 118)
        : snippetFor(entry.text || entry.commands, tokens, 148);
      if (rawSnippet) {
        const snip = element('p', useCmd ? 'search-snippet cmd-line' : 'search-snippet');
        appendHighlighted(snip, rawSnippet, tokens);
        li.append(snip);
      }

      li.addEventListener('pointerenter', () => setActive(idx));
      li.addEventListener('click', () => activateResult(entry));
      frag.append(li);
    });
    list.replaceChildren(frag);
    setActive(0);
  }

  function renderResults() {
    if (!index) return;
    const raw = input.value.replace(/^\s*\$\s*/, '').trim();
    const phrase = raw.toLowerCase();
    const tokens = Array.from(new Set(phrase.split(/\s+/).filter(Boolean)));
    const suffix = offlineLocalOnly ? ' · current page offline' : '';

    if (!tokens.length) {
      const quick = QUICK_LINKS.map(url => index.find(e => e.url === url)).filter(Boolean);
      activeResults = quick.length ? quick : index.slice(0, 8);
      meta.textContent = 'Quick links' + suffix;
      renderItems(activeResults, []);
      return;
    }

    let scored = [];
    for (const entry of index) {
      const score = scoreEntry(entry, phrase, tokens, true);
      if (score > 0) scored.push({ entry, score });
    }
    let partial = false;
    if (!scored.length && tokens.length > 1) {
      partial = true;
      for (const entry of index) {
        const score = scoreEntry(entry, phrase, tokens, false);
        if (score > 0) scored.push({ entry, score });
      }
    }
    scored.sort((a, b) => b.score - a.score || (a.entry.page === currentPage ? -1 : b.entry.page === currentPage ? 1 : 0));
    activeResults = scored.slice(0, 14).map(item => item.entry);

    if (!activeResults.length) {
      meta.textContent = '0 results' + suffix;
      input.removeAttribute('aria-activedescendant');
      activeIndex = -1;
      renderEmpty(raw);
      return;
    }
    const countText = scored.length === 1 ? '1 result' : scored.length + ' results';
    meta.textContent = (partial ? countText + ' (partial)' : countText) + suffix;
    renderItems(activeResults, tokens);
  }

  async function openSearch() {
    if (!backdrop.hidden) {
      input.focus();
      input.select();
      return;
    }
    lastFocus = document.activeElement;
    closeMenu();
    backdrop.hidden = false;
    document.body.classList.add('search-open');
    input.focus();
    if (!index) {
      meta.textContent = 'Loading index…';
      await ensureIndex();
    }
    renderResults();
    input.focus();
  }

  function closeSearch(restoreFocus = true) {
    if (backdrop.hidden) return;
    backdrop.hidden = true;
    document.body.classList.remove('search-open');
    if (restoreFocus && lastFocus && typeof lastFocus.focus === 'function') {
      lastFocus.focus();
    }
  }

  trigger.addEventListener('click', openSearch);
  closeBtn.addEventListener('click', () => closeSearch(true));
  backdrop.addEventListener('click', event => {
    if (event.target === backdrop) closeSearch(true);
  });
  input.addEventListener('input', renderResults);

  dialog.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      closeSearch(true);
      return;
    }
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      if (activeResults.length) setActive(activeIndex + 1);
      return;
    }
    if (event.key === 'ArrowUp') {
      event.preventDefault();
      if (activeResults.length) setActive(activeIndex - 1);
      return;
    }
    if (event.key === 'Enter' && event.target === input) {
      if (activeIndex >= 0 && activeResults[activeIndex]) {
        event.preventDefault();
        activateResult(activeResults[activeIndex]);
      }
      return;
    }
    if (event.key === 'Tab') {
      const focusables = [input, closeBtn, ...list.querySelectorAll('.search-suggestions button')];
      if (!focusables.length) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
  });

  document.addEventListener('keydown', event => {
    const key = event.key.toLowerCase();
    if ((event.metaKey || event.ctrlKey) && !event.altKey && !event.shiftKey && key === 'k') {
      event.preventDefault();
      if (backdrop.hidden) openSearch();
      else closeSearch(true);
      return;
    }
    if (backdrop.hidden && event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey) {
      const el = document.activeElement;
      const tag = el ? el.tagName : '';
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el?.isContentEditable) return;
      event.preventDefault();
      openSearch();
    }
  });

  // Preload quietly on HTTP so first modal open feels instantaneous.
  if (location.protocol !== 'file:') {
    if ('requestIdleCallback' in window) requestIdleCallback(() => ensureIndex(), { timeout: 2000 });
    else setTimeout(() => ensureIndex(), 400);
  }
  checkPendingFlash();
}

initSearch();
