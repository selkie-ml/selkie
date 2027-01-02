'use strict';

(() => {
  // The same records are embedded for file:// and published in data/benchmarks.json.
  const platforms = JSON.parse(document.getElementById('pareto-data').textContent);
  const yTicks = [10, 25, 50, 100, 250, 500, 1000, 2000, 4000, 6000, 8000];

  function html(tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    if (text != null) node.textContent = text;
    return node;
  }

  function svg(tag, attrs, text) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text != null) node.textContent = text;
    return node;
  }

  const precision = s => s.engine.includes(s.precision) ? '' : s.precision;
  const engineLabel = s => (s.version && !s.engine.includes(s.version)) ? s.engine + ' ' + s.version : s.engine;
  const selkieLabel = selkie => 'Selkie' + (selkie?.version ? ' ' + selkie.version : '');
  const name = s => engineLabel(s) + ' (' + [precision(s), s.context].filter(Boolean).join(', ') + ')';
  const rate = n => n.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const mbits = n => (n === 0 ? '0.0' : n) + ' mbits';
  const multiple = ratio => ratio.toFixed(2) + '×';
  const primary = tab => tab.series.find(s => s.style === 'selkie');

  // Compare device throughput at recorded concurrency only. HTTP interactivity
  // is measured separately, so it must never be reconstructed from throughput.
  function ratios(tab, point) {
    if (tab.comparison === 'mixed') return [];
    return tab.series.filter(s =>
      s.style !== 'selkie' && s.role !== 'variant' && !/^Selkie\b/i.test(s.engine)
    ).flatMap(s => {
      const other = s.points.find(p => p.c === point.c);
      if (!(other?.y > 0)) return [];
      let label = engineLabel(s);
      if (tab.comparison === 'p512') label = 'vLLM ' + s.precision + ' (1k/1k)';
      else if (precision(s) && s.precision !== primary(tab).precision) label += ' ' + s.precision;
      return [{ series: s, label, c: point.c, value: point.y / other.y, reference: other.y }];
    });
  }

  // At each concurrency c, compare against the fastest baseline (highest tok/s).
  function fastestBaselineRatio(tab, point) {
    const list = ratios(tab, point);
    if (!list.length) return null;
    return list.reduce((a, b) => a.reference > b.reference ? a : b);
  }

  function caption(tab) {
    const selkie = primary(tab);
    const points = selkie?.points;
    const failed = points?.find(p => p.parity_ok === false);
    if (failed) {
      let note = selkie.precision + ' failed the batched greedy check at c=' + failed.c + '.';
      if (failed.kl_mbits != null) note += ' Reported KL was ' + mbits(failed.kl_mbits) + '.';
      return [note, tab.note].filter(Boolean).join(' ');
    }
    if (tab.comparison === 'sweep') {
      const valid = points.filter(p => p.parity_ok !== false);
      const best = valid.map(p => fastestBaselineRatio(tab, p)).filter(Boolean);
      if (best.length) {
        const sweep = best.map(r => multiple(r.value) + ' at c=' + r.c);
        const target = best.every(r => r.label === best[0].label) ? best[0].label : 'fastest baseline';
        return selkieLabel(selkie) + ' throughput vs ' + target + ' · ' + sweep.join('  ·  ');
      }
    }
    if (tab.comparison === 'p512') {
      const p = points[0];
      const gptq = fastestBaselineRatio(tab, p);
      return 'At c=4, ' + selkieLabel(selkie) + ' reaches ' + multiple(p.y / p.vllm_p512_tok_s) +
        ' vs the separate vLLM p512 run (' + p.vllm_p512_tok_s + ' tok/s) and ' +
        multiple(gptq.value) + ' vs the plotted ' + gptq.label + ' run (' + gptq.reference + ' tok/s).';
    }
    return tab.note;
  }

  function stats(tab) {
    const strip = html('dl', 'pareto-stats');
    function stat(title, value, detail) {
      const cell = html('div', 'pareto-stat');
      const dd = html('dd', '', value);
      dd.append(html('small', '', detail));
      cell.append(html('dt', '', title), dd);
      strip.append(cell);
    }

    const selkie = primary(tab);
    const allSamples = (selkie ? [selkie] : tab.series).flatMap(s =>
      s.points.map(p => ({ ...p, engine: selkie ? selkieLabel(selkie) : s.engine + ' ' + s.precision })));
    const passing = allSamples.filter(p => p.parity_ok !== false);
    const samples = passing.length ? passing : allSamples;
    function peak(title, key, unit) {
      const best = samples.reduce((a, b) => a[key] > b[key] ? a : b);
      stat(title, rate(best[key]) + ' ' + unit, best.engine + ' · c=' + best.c);
    }
    peak('Peak Interactivity', 'x', 'tok/s/user');
    peak('Peak Throughput', 'y', 'tok/s/device');

    if (!selkie) {
      stat('Best Speedup', '—', 'Baseline only');
    } else if (tab.comparison === 'mixed') {
      stat('Best Speedup', 'Mixed precision', 'Q4 vs BF16');
    } else if (tab.comparison === 'p512') {
      const p = samples[0];
      stat('Best Speedup', multiple(p.y / p.vllm_p512_tok_s), 'vs vLLM p512 · c=' + p.c);
    } else {
      const best = samples.map(p => fastestBaselineRatio(tab, p)).filter(Boolean).sort((a, b) => b.value - a.value)[0];
      if (best) stat(best.value < 1 ? 'Best Throughput Ratio' : 'Best Speedup',
        multiple(best.value), 'vs ' + best.label + ' · c=' + best.c);
      else stat('Best Speedup', '—', 'No external baseline');
    }
    stat('Parity / Precision', tab.precision, tab.detail);
    return strip;
  }

  function details(tab, series, p) {
    const lines = [name(series) + ' · c=' + p.c, rate(p.y) + ' tok/s/device', rate(p.x) + ' tok/s/user'];
    if (p.format) lines.push(p.format);
    if (p.ms != null) lines.push(p.ms.toFixed(3) + ' ms/step');
    const selkie = primary(tab);
    if (series === selkie) {
      for (const r of ratios(tab, p)) lines.push(multiple(r.value) + ' vs ' + r.label);
      if (p.vllm_p512_tok_s) lines.push(multiple(p.y / p.vllm_p512_tok_s) + ' vs vLLM p512');
      if (tab.comparison === 'mixed') lines.push('Mixed precision · Q4 vs BF16');
      if (tab.comparison === 'sweep') lines.push(tab.detail);
    } else if (selkie && series.role !== 'variant') {
      const match = selkie.points.find(other => other.c === p.c);
      const ratio = match && ratios(tab, match).find(r => r.series === series);
      if (ratio) {
        const engine = tab.comparison === 'p512' ? selkieLabel(selkie) + ' p512' :
          [engineLabel(selkie), precision(selkie)].filter(Boolean).join(' ');
        lines.push(engine + ' · ' + multiple(ratio.value) + ' vs this baseline');
      }
    }
    const parity = p.parity_ok ?? p.parity;
    if (parity != null) lines.push(parity ? 'Parity passed' : 'Parity failed');
    if (p.matches_vs_v1) lines.push(p.matches_vs_v1 + '/16 exact vs v1');
    if (series.parity_exact) lines.push(series.parity_exact + ' exact greedy');
    const kl = p.kl_mbits ?? series.kl_mbits;
    if (kl != null) lines.push('KL ' + mbits(kl));
    if (p.roof_pct != null) lines.push(p.roof_pct + '% of bandwidth roof');
    if (p.hbm_pct != null) lines.push(p.hbm_pct + '% of HBM copy');
    if (p.rel_l2 != null) lines.push('Relative L2 ' + p.rel_l2);
    if (p.ttft_ms != null) lines.push('First token ' + p.ttft_ms + ' ms');
    if (p.gbs != null) lines.push(p.gbs + ' GB/s');
    return lines;
  }

  function marker({ style, role }) {
    const group = svg('g', { class: 'pareto-marker' });
    if (style === 'selkie') {
      group.append(svg('circle', { r: 12, fill: 'currentColor', opacity: 0.14, stroke: 'none' }),
        svg('path', { d: 'M0 -8 L8 0 0 8 -8 0 Z' }),
        svg('path', { d: 'M0 -5 L1.3 -1.3 5 0 1.3 1.3 0 5 -1.3 1.3 -5 0 -1.3 -1.3 Z', fill: 'currentColor', stroke: 'none' }));
    } else if (style === 'sky') {
      group.append(svg('path', { d: 'M0 -6.5 L6 5 -6 5 Z' }));
    } else if (style === 'amber') {
      // Keep the primary diamond visible where a variant shares its point.
      group.append(svg('rect', { x: -5, y: -5, width: 10, height: 10, fill: role === 'variant' ? 'none' : 'inherit' }));
    } else {
      group.append(svg('circle', { r: 5.5 }));
    }
    return group;
  }

  function legend(tab) {
    const row = html('div', 'pareto-legend');
    for (const s of tab.series) {
      const item = html('span', 'curve-' + s.style);
      const key = svg('svg', { viewBox: '-20 -12 40 24', width: 40, height: 24, 'aria-hidden': true });
      key.append(svg('path', { class: 'pareto-line', d: 'M-20 0 H20',
        'stroke-dasharray': s.role === 'variant' ? '5 5' : 'none' }), marker(s));
      item.append(key, name(s));
      row.append(item);
    }
    return row;
  }

  function axes(plot, points, width, height) {
    const small = width < 600;
    const left = small ? 55 : 78, right = width - (small ? 14 : 24);
    const top = 18, bottom = height - 57;
    const max = Math.max(...points.map(p => p.x));
    const target = max / (small ? 4 : 7);
    const unit = 10 ** Math.floor(Math.log10(target));
    const step = [1, 2, 2.5, 4, 5, 10].find(n => n * unit >= target) * unit;
    const end = Math.ceil(max * 1.09 / step) * step;
    const logs = points.map(p => Math.log10(p.y));
    const minLog = Math.min(...logs) - 0.16, maxLog = Math.max(...logs) + 0.22;
    const x = value => left + value / end * (right - left);
    const y = value => bottom - (Math.log10(value) - minLog) / (maxLog - minLog) * (bottom - top);

    const grid = svg('g', { class: 'pareto-grid', 'aria-hidden': true });
    for (let tick = 0; tick <= end; tick += step) {
      grid.append(svg('line', { x1: x(tick), x2: x(tick), y1: top, y2: bottom }),
        svg('text', { x: x(tick), y: bottom + 20, class: 'x-tick' }, tick));
    }
    for (const tick of yTicks) {
      if (y(tick) < top || y(tick) > bottom) continue;
      grid.append(svg('line', { x1: left, x2: right, y1: y(tick), y2: y(tick) }),
        svg('text', { x: left - 10, y: y(tick) + 4, class: 'y-tick' }, tick < 1000 ? tick : tick / 1000 + 'k'));
    }
    grid.append(svg('path', { d: 'M' + left + ' ' + top + 'V' + bottom + 'H' + right }),
      svg('text', { x: (left + right) / 2, y: height - 13, class: 'axis-title' }, 'Interactivity (tok/s/user)'),
      svg('text', { transform: 'translate(20 ' + (top + bottom) / 2 + ') rotate(-90)', class: 'axis-title' },
        'Throughput (tok/s/device) · log₁₀'));
    const better = { x: right - 88, y: top, width: 88, height: 28 };
    const badge = svg('g', { class: 'pareto-better', transform: 'translate(' + better.x + ' ' + top + ')' });
    badge.append(svg('rect', { width: 88, height: 28, rx: 14 }), svg('text', { x: 13, y: 19 }, 'Better'),
      svg('path', { d: 'M62 19 L72 9 M63 9 H72 V18' }));
    plot.append(grid, badge);
    return { left, right, top, bottom, better, x, y };
  }

  function overlap(a, b, margin = 3) {
    return a.x < b.x + b.width + margin && b.x < a.x + a.width + margin &&
      a.y < b.y + b.height + margin && b.y < a.y + a.height + margin;
  }

  // Separating axes for a segment and a label rectangle.
  function crosses(box, [a, b]) {
    const vx = b.x - a.x, vy = b.y - a.y;
    const cross = (box.x + box.width / 2 - a.x) * vy - (box.y + box.height / 2 - a.y) * vx;
    return Math.abs(cross) <= (Math.abs(vy) * box.width + Math.abs(vx) * box.height) / 2 &&
      overlap(box, { x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), width: Math.abs(vx), height: Math.abs(vy) });
  }

  // Prefer short horizontal offsets. Near an edge, slide the label along
  // the boundary before considering a more distant position.
  function placeLabels(points, bounds, segments) {
    const occupied = [bounds.better, ...points.map(p => ({ x: p.x - 9, y: p.y - 9, width: 18, height: 18 }))];
    const directions = [[1, 0], [-1, 0], [0, -1], [0, 1], [1, -1], [-1, -1], [1, 1], [-1, 1]];
    for (const p of points) {
      const width = Math.ceil(p.label.length * 0.62 * 13) + 10, height = 20;
      let best, score = Infinity;
      for (const gap of [13, 24, 36, 50, 68, 90, 116, 144]) {
        for (const [dx, dy] of directions) {
          const x = Math.max(bounds.left + 2, Math.min(bounds.right - width - 2, p.x + dx * (width / 2 + gap) - width / 2));
          const y = Math.max(bounds.top, Math.min(bounds.bottom - height - 2, p.y + dy * (height / 2 + gap) - height / 2));
          const box = { x, y, width, height };
          if (occupied.some(b => overlap(b, box))) continue;
          let cost = gap + (dy ? dx ? 7 : 4 : 0);
          if (segments.some(segment => crosses(box, segment))) cost += 32;
          const leader = [p, { x: x + width / 2, y: y + height / 2 }];
          if (occupied.slice(points.length + 1).some(label => crosses(label, leader))) cost += 35;
          if (cost < score) { best = box; score = cost; }
        }
        if (score <= gap + 7) break;
      }
      // Coincident measurements can exhaust all eight directions on mobile.
      // Search the interior for the closest free slot, off the radial grid.
      if (!best) {
        for (let y = bounds.top + 2; y <= bounds.bottom - height - 2; y += 4) {
          for (let x = bounds.left + 2; x <= bounds.right - width - 2; x += 4) {
            const box = { x, y, width, height };
            const cost = Math.hypot(x + width / 2 - p.x, y + height / 2 - p.y);
            if (cost >= score || occupied.some(b => overlap(b, box))) continue;
            best = box;
            score = cost;
          }
        }
      }
      if (!best) best = { x: bounds.left + 2, y: bounds.top + 2, width, height };
      p.box = best;
      occupied.push(best);
    }
  }

  function draw(host, tab, width) {
    const height = 390;
    // Keep the publication viewBox while reflowing the labels in CSS pixels.
    const chart = svg('svg', {
      class: 'pareto-svg', viewBox: '0 0 1120 390', preserveAspectRatio: 'none',
      role: 'group', 'aria-label': tab.label + ' · Interactivity vs throughput (log scale)'
    });
    chart.style.aspectRatio = width + ' / ' + height;
    const plot = svg('g', { transform: 'scale(' + 1120 / width + ' 1)' });
    chart.append(plot);
    const bounds = axes(plot, tab.series.flatMap(s => s.points), width, height);
    const points = [], segments = [];
    for (const series of tab.series) {
      const curve = series.points.map(p => ({
        x: bounds.x(p.x), y: bounds.y(p.y), label: 'c=' + p.c, series, data: p
      }));
      points.push(...curve);
      if (curve.length < 2) continue;
      for (let i = 1; i < curve.length; i++) segments.push([curve[i - 1], curve[i]]);
      plot.append(svg('polyline', {
        class: 'pareto-line curve-' + series.style,
        'stroke-dasharray': series.role === 'variant' ? '5 5' : 'none',
        points: curve.map(p => p.x + ',' + p.y).join(' ')
      }));
    }
    placeLabels(points, bounds, segments);
    const leaders = svg('g', { class: 'pareto-leader' });
    plot.append(leaders);
    const tip = html('div', 'pareto-tip');
    tip.hidden = true;
    tip.setAttribute('role', 'tooltip');
    for (const p of points) {
      const b = p.box;
      const lines = details(tab, p.series, p.data);
      const point = svg('g', {
        class: 'pareto-point curve-' + p.series.style, tabindex: 0,
        role: 'img', 'aria-label': lines.join(' · ')
      });
      const labelX = b.x + b.width / 2, labelY = b.y + b.height / 2;
      if (Math.hypot(labelX - p.x, labelY - p.y) > 36) {
        leaders.append(svg('line', { class: 'curve-' + p.series.style, x1: p.x, y1: p.y, x2: labelX, y2: labelY }));
      }
      const hit = svg('g', { transform: 'translate(' + p.x + ' ' + p.y + ')' });
      hit.append(svg('circle', { r: 12, class: 'pareto-hit' }), marker(p.series));
      point.append(hit, svg('rect', { ...b, rx: 6, class: 'pareto-pill' }),
        svg('text', { x: labelX, y: labelY + 4.5 }, p.label));
      plot.append(point);

      function show() {
        tip.replaceChildren(...lines.map((line, i) => html(i ? 'div' : 'strong', '', line)));
        tip.className = 'pareto-tip curve-' + p.series.style;
        tip.hidden = false;
        const x = p.x * host.clientWidth / width;
        const y = p.y * host.clientHeight / height;
        const left = x + tip.offsetWidth + 24 < host.clientWidth ? x + 17 : x - tip.offsetWidth - 17;
        tip.style.left = Math.max(4, left) + 'px';
        const top = left < 0 && y > tip.offsetHeight + 18 ? y - tip.offsetHeight - 18 :
          left < 0 ? y + 18 : y - tip.offsetHeight / 2;
        tip.style.top = Math.max(4, Math.min(top, host.clientHeight - tip.offsetHeight - 4)) + 'px';
      }
      point.addEventListener('pointerenter', show);
      point.addEventListener('focus', show);
      point.addEventListener('pointerleave', () => { if (document.activeElement !== point) tip.hidden = true; });
      point.addEventListener('blur', () => { tip.hidden = true; });
      point.addEventListener('keydown', event => {
        if (event.key === 'Escape') tip.hidden = true;
      });
    }
    host.replaceChildren(chart, tip);
  }

  function mount(platform) {
    const card = document.getElementById('pareto-' + platform.id);
    if (platform.highlights?.length) {
      const chips = html('div', 'pareto-chips');
      for (const text of platform.highlights) chips.append(html('span', 'pareto-chip', text));
      card.append(chips);
    }
    const list = html('div', 'pareto-tabs');
    list.setAttribute('role', 'tablist');
    list.setAttribute('aria-label', platform.hardware + ' model');
    card.append(list);
    const tabs = platform.tabs.map((tab, i) => {
      const button = html('button', '', tab.label);
      const panel = html('div', 'pareto-panel');
      button.id = card.id + '-tab-' + i;
      button.type = 'button';
      button.setAttribute('role', 'tab');
      panel.id = card.id + '-panel-' + i;
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', button.id);
      button.setAttribute('aria-controls', panel.id);
      list.append(button);
      card.append(panel);
      const badge = html('span', 'pareto-badge' + (tab.caution ? ' caution' : ''), tab.badge);
      const plot = html('div', 'pareto-plot');
      panel.append(badge, plot, legend(tab), stats(tab));
      const note = caption(tab);
      if (note) panel.append(html('p', 'pareto-note', note));
      button.addEventListener('click', () => select(i));
      button.addEventListener('keydown', event => {
        const n = tabs.length;
        const keys = { ArrowLeft: (i + n - 1) % n, ArrowRight: (i + 1) % n, Home: 0, End: n - 1 };
        const next = keys[event.key];
        if (next == null) return;
        event.preventDefault();
        select(next);
        tabs[next].button.focus();
      });
      return { button, panel, plot, tab };
    });

    let active;
    function render() {
      const width = Math.min(1120, Math.max(320, active.plot.clientWidth || 1120));
      if (active.width === width) return;
      draw(active.plot, active.tab, width);
      active.width = width;
    }
    function select(index) {
      active = tabs[index];
      for (const item of tabs) {
        const selected = item === active;
        item.button.setAttribute('aria-selected', selected);
        item.button.tabIndex = selected ? 0 : -1;
        item.panel.hidden = !selected;
      }
      render();
    }
    select(0);
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(render).observe(card);
  }

  platforms.forEach(mount);
})();
