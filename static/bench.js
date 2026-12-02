'use strict';

const byId = id => document.getElementById(id);
const state = {catalog: null, capture: null, operation: 'scatter', result: null, picked: null, busy: false};
const pairOps = new Set(['repeat', 'original-return', 'empty-stability']);
const groupPlan = [
  ['Acquisition', ['native-frame', 'detector-check', 'fringe-trace', 'phase-residuals', 'phase-sampling', 'harmonic-audit']],
  ['Image channels', ['transmission', 'phase', 'scatter', 'complex-visibility', 'mapped-regions', 'phase-gradient', 'native-coherence']],
  ['Validation', ['directional-tensor', 'orientation', 'angular-witness', 'sensitivity-series', 'repeat', 'direction-influence', 'empty-stability']],
  ['Source checks', ['source-coverage', 'source-check', 'original-return']],
];
const friendly = {
  native_grid: 'Native grid', acquisition_provenance: 'Acquisition provenance',
  turn: 'Recorded turn', marked_pixels: 'Marked pixels', shared_ratio_pixels: 'Relative ratio pixels',
  supported_pixels: 'Supported pixels', witness_error: 'Independent error', original_count: 'Originals',
  comparatively_used: 'Used in comparison', total_pixels: 'Checked pixels',
};
const labelKey = key => friendly[key] || key.replaceAll('_', ' ').replace(/^./, s => s.toUpperCase());
const formatted = value => typeof value === 'number' ? Intl.NumberFormat('en', {
  maximumSignificantDigits: 5,
}).format(value) : (value == null ? '—' : String(value));
const numericList = value => value.split(',').map(token => Number(token.trim()));
const strings = value => value.split(',').map(token => token.trim()).filter(Boolean);
const groups = value => value.split(';').map(part => numericList(part));

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function say(text, error = false, target = 'status-banner') {
  const node = byId(target);
  node.textContent = text;
  node.dataset.error = String(error);
}

async function api(url, method = 'GET', content) {
  const init = {method};
  if (content instanceof FormData) init.body = content;
  else if (content !== undefined) {
    init.headers = {'Content-Type': 'application/json'};
    init.body = JSON.stringify(content);
  }
  const response = await fetch(url, init);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || 'The workbench could not complete the request.');
  return result;
}

function activeOperation() {
  return state.catalog?.operations.find(item => item.id === state.operation);
}

function blockControls(value) {
  state.busy = value;
  byId('run').disabled = value || !state.capture;
  byId('save').disabled = value || !state.result || state.result.status === 'saved';
  byId('open-demo').disabled = value;
  byId('capture-select').disabled = value;
  for (const button of document.querySelectorAll('#operation-nav button, #saved-list button'))
    button.disabled = value;
}

async function withBusy(fn, target = 'status-banner') {
  if (state.busy) return;
  blockControls(true);
  try {
    await fn();
  } catch (error) {
    say(error.message, true, target);
  } finally {
    blockControls(false);
  }
}

function applyCatalog(catalog, preferred) {
  if (catalog.operations) state.catalog = catalog;
  else state.catalog = {...state.catalog, ...catalog};
  const options = byId('capture-select');
  const previous = preferred || state.capture?.id;
  options.replaceChildren(new Option(state.catalog.captures.length ? 'Choose a study' : 'No acquisitions loaded', ''));
  for (const result of state.catalog.captures) options.add(new Option(result.title, result.id));
  options.value = previous && state.catalog.captures.some(entry => entry.id === previous) ? previous : '';
  state.capture = state.catalog.captures.find(item => item.id === options.value) || null;
  renderNav();
  renderSaved();
  renderHead();
}

function renderNav() {
  const nav = byId('operation-nav');
  nav.replaceChildren();
  for (const [label, ids] of groupPlan) {
    const group = element('div', undefined, 'nav-group');
    group.append(element('span', label, 'group-title'));
    for (const id of ids) {
      const entry = state.catalog.operations.find(item => item.id === id);
      if (!entry) continue;
      const button = element('button', entry.title, 'nav-item');
      button.type = 'button';
      button.dataset.operation = id;
      if (id === state.operation) button.setAttribute('aria-current', 'page');
      button.addEventListener('click', () => {
        state.operation = id;
        state.result = null;
        state.picked = null;
        state.proposedRepeat = null;
        clearResult();
        renderNav();
        renderHead();
      });
      group.append(button);
    }
    nav.append(group);
  }
}

function renderSaved() {
  const mount = byId('saved-list');
  mount.replaceChildren();
  if (!state.catalog.saved.length) {
    mount.append(element('p', 'No saved measurements'));
    return;
  }
  for (const entry of state.catalog.saved) {
    const button = element('button', entry.label);
    button.type = 'button';
    button.dataset.result = entry.id;
    button.addEventListener('click', () => withBusy(async () => {
      const loaded = await api('/api/results/' + entry.id);
      state.operation = loaded.operation;
      state.result = loaded;
      applyCatalog(state.catalog, loaded.capture_id);
      renderResult();
      say('Reopened saved measurement.');
    }));
    mount.append(button);
  }
}

function renderHead() {
  const chosen = activeOperation();
  if (!chosen) return;
  const cap = state.capture;
  byId('work-title').textContent = chosen.title;
  byId('work-hint').textContent = chosen.hint;
  byId('work-context').textContent = cap?.title || 'Woven laminate';
  byId('study-kind').textContent = cap ? [cap.kind === 'synthetic' ? 'Synthetic study' : 'Observed study',
    cap.turns.length + ' turns'].join(' · ') : '';
  byId('input-panel').hidden = !cap;
  byId('run').disabled = state.busy || !cap;
  if (cap) renderControls(chosen);
  else clearResult();
}

function choose(items, idKey, titleKey) {
  return items.map(item => [item[idKey], item[titleKey]]);
}

function choicesForTurns(turns) {
  return turns.map(turn => [turn.id,
    turn.label + ' · q ' + formatted(turn.sensitivity)]);
}

function alternateCapture() {
  const selector = byId('f-repeat_capture_id');
  const id = selector?.value;
  return state.catalog.captures.find(item => item.id === id);
}

function defaultFrame() {
  return state.capture.turns[0].empty[0];
}

function showTextField(mount, key, label, boxType, value, placeholder) {
  const item = element('label', undefined, 'fields');
  item.htmlFor = 'f-' + key;
  item.append(element('span', label));
  const input = element('input');
  input.id = 'f-' + key;
  input.dataset.param = key;
  input.dataset.kind = boxType;
  input.type = boxType === 'number' ? 'number' : 'text';
  if (input.type === 'number') input.step = 'any';
  if (value !== undefined && value !== null)
    input.value = Array.isArray(value) ? value.join(', ') : value;
  if (placeholder) input.placeholder = placeholder;
  item.append(input);
  mount.append(item);
  return input;
}

function showSelect(mount, key, label, alternatives, defaultValue) {
  const item = element('label', undefined, 'fields');
  item.htmlFor = 'f-' + key;
  item.append(element('span', label));
  const select = element('select');
  select.id = 'f-' + key;
  select.dataset.param = key;
  select.dataset.kind = 'text';
  if (alternatives.length === 0) alternatives.push(['', 'Unavailable in this acquisition']);
  for (const [value, text] of alternatives) select.add(new Option(text, value));
  if (defaultValue !== undefined && alternatives.some(row => row[0] === defaultValue))
    select.value = defaultValue;
  item.append(select);
  mount.append(item);
  return select;
}

const numberFields = {
  drift_limit_adu: ['Drift check (ADU)', 60],
  limit: ['Screening level', null],
  minimum_fraction: ['Axis anisotropy threshold', .18],
  minimum_gap: ['Minimum attenuation gap', .04],
  level: ['Physical channel threshold', .35],
  component_min_pixels: ['Smallest region (pixels)', 12],
  residual_marker: ['Fractional residual marker', .005],
  phase_sectors: ['Reported phase sectors', 4],
  carrier_floor: ['Carrier floor (relative)', .045],
  maximum_phase_gap_rad: ['Largest acceptable phase gap (rad)', 2.5],
  maximum_phase_condition: ['Local phase condition limit', 24],
  edge_limit: ['Neighbor slope agreement (rad/mm)', 1.8],
  projection_angle: ['Projected grating axis (deg)', null],
  harmonic_marker: ['Relative harmonic screen', .008],
  direction_limit: ['Held attenuation difference', .07],
  axis_minimum: ['Resolvable principal anisotropy', .13],
  reference_mean_limit: ['Empty mean relative tolerance', .05],
  reference_visibility_limit: ['Empty visibility tolerance', .025],
  reference_phase_limit: ['Empty phase tolerance (rad)', .095],
  window_radius: ['Window radius (native pixels)', 3],
  window_support: ['Minimum local support fraction', .8],
  cancellation_limit: ['Cancellation reporting level', .045],
};
const secondaryLabels = {
  turn_id: 'Recorded turn', witness_turn_id: 'Independent witness',
  return_turn_id: 'Matching return turn', second_turn_id: 'Second sensitivity turn',
};

function currentValues() {
  return {...(state.result?.result?.options || {}), ...(state.picked ? {point: state.picked} : {})};
}

function turnOptions(key) {
  const cap = state.capture;
  if (key === 'witness_turn_id') return choicesForTurns(cap.turns.filter(turn => turn.role === 'witness'));
  if (key === 'return_turn_id') {
    const other = alternateCapture();
    const current = cap.turns.find(turn => turn.id === byId('f-turn_id')?.value);
    return [['', 'Match physical condition automatically'], ...choicesForTurns((other?.turns || []).filter(turn =>
      current && Math.abs(turn.angle_deg - current.angle_deg) < .001 &&
      Math.abs(turn.sensitivity - current.sensitivity) < .001 && turn.role === current.role))];
  }
  if (key === 'second_turn_id') {
    const current = cap.turns.find(turn => turn.id === byId('f-turn_id')?.value);
    return choicesForTurns(cap.turns.filter(turn => current && turn.id !== current.id &&
      Math.abs(current.angle_deg - turn.angle_deg) < .001 &&
      Math.abs(current.sensitivity - turn.sensitivity) > .001));
  }
  const turns = state.operation === 'sensitivity-series' ? cap.turns.filter(turn => cap.turns.some(test =>
    Math.abs(test.angle_deg - turn.angle_deg) < .001 &&
    Math.abs(test.sensitivity - turn.sensitivity) > .001)) : cap.turns;
  return choicesForTurns(turns);
}

const optionsCollection = id => document.querySelectorAll('#' + id + ' [data-param]');

function fieldValue(node) {
  const value = node.value.trim();
  if (!value) return undefined;
  const codecs = {number: Number, list: numericList, strings, matrix: groups};
  return codecs[node.dataset.kind]?.(value) ?? value;
}

function inputSettings() {
  const settings = {};
  const special = {};
  for (const panel of ['controls', 'advanced-controls']) {
    for (const field of optionsCollection(panel)) {
      const value = fieldValue(field);
      if (value === undefined) continue;
      const key = field.dataset.param;
      if (key === 'repeat_capture_id') special[key] = value;
      else settings[key] = value;
    }
  }
  return {options: settings, ...special};
}

function renderField(mount, key, opts) {
  const cap = state.capture;
  if (key === 'repeat_capture_id') {
    const other = state.catalog.captures.filter(item => item.id !== cap.id);
    showSelect(mount, key, 'Comparison study', choose(other, 'id', 'title'),
      state.result?.repeat_capture_id);
  } else if (key === 'frame_id' || key === 'second_frame_id') {
    const source = key === 'second_frame_id' && pairOps.has(state.operation) ? alternateCapture() : cap;
    let choices = (source?.frames || []).filter(frame => state.operation !== 'detector-check' || frame.role !== 'covered');
    const fallback = state.operation === 'source-check' && source?.diagnostics?.length
      ? source.diagnostics[0] : source?.turns[0].empty[0];
    const frameChoices = choices.map(frame => [frame.id, frame.label]);
    if (key === 'second_frame_id' && !pairOps.has(state.operation)) frameChoices.unshift(['', 'Choose if required']);
    showSelect(mount, key, key === 'frame_id' ? 'Native original' : 'Other native original',
      frameChoices, opts[key] || fallback || defaultFrame());
  } else if (secondaryLabels[key]) {
    showSelect(mount, key, secondaryLabels[key], turnOptions(key), opts[key]);
  } else if (key === 'turn_ids' || key === 'frame_ids') {
    showTextField(mount, key, key === 'turn_ids' ? 'Turn IDs (optional)' : 'Original IDs (optional)',
      'strings', opts[key], key === 'turn_ids' ? 'Use declared fit turns' : 'Use default phase series');
  } else if (key === 'point') {
    showTextField(mount, key, 'Probe (column, row)', 'list',
      opts.point || [Math.floor(cap.grid.width / 2), Math.floor(cap.grid.height / 2)]);
  } else if (key === 'check_id') {
    showSelect(mount, key, 'Reference check', choose(state.catalog.source_checks, 'id', 'title'), opts[key]);
  } else if (key === 'field') {
    showSelect(mount, key, 'Channel', [['scatter', 'Visibility loss'], ['transmission', 'Transmission'],
      ['phase', 'Absolute phase departure']], opts[key]);
  } else if (key === 'channel') {
    showSelect(mount, key, 'Phase series', [['specimen', 'Specimen'], ['empty', 'Empty']], opts[key]);
  } else if (numberFields[key]) {
    const [label, value] = numberFields[key];
    showTextField(mount, key, label, 'number', opts[key] ?? value, 'Use default');
  }
}

function renderSourceExtras(mount, settings) {
  const key = byId('f-check_id')?.value;
  if (key === 'edge-spread')
    showTextField(mount, 'edge_points', 'Edge points (x,y;x,y)', 'matrix', settings.edge_points?.map(p => p.join(',')).join(';'), '56,20; 61,75');

}

function renderControls(spec, supplied) {
  const mount = byId('controls');
  const extras = byId('advanced-controls');
  mount.replaceChildren();
  extras.replaceChildren();
  const options = supplied || currentValues();
  if (spec.controls.includes('repeat_capture_id')) renderField(mount, 'repeat_capture_id', options);
  for (const key of spec.controls) {
    if (key !== 'repeat_capture_id') renderField(mount, key, options);
  }
  showTextField(extras, 'roi', 'Region (left, top, right, bottom)', 'list', options.roi, 'Entire native field');
  if (!['native-frame', 'detector-check', 'source-coverage', 'source-check', 'original-return'].includes(spec.id)) {
    showTextField(extras, 'minimum_steps', 'Required phases', 'number', options.minimum_steps ?? 5);
    showTextField(extras, 'residual_limit', 'Fit residual limit', 'number', options.residual_limit ?? .018);
    showTextField(extras, 'visibility_floor', 'Visibility floor', 'number', options.visibility_floor ?? .025);
  }
  if (spec.id === 'source-check') renderSourceExtras(extras, options);
  if (['scatter', 'phase', 'transmission'].includes(spec.id)) {
    showTextField(extras, 'line_start', 'Profile start (x, y)', 'list', options.line_start);
    showTextField(extras, 'line_end', 'Profile end (x, y)', 'list', options.line_end);
  }
  for (const id of ['repeat_capture_id', 'turn_id', 'check_id']) {
    byId('f-' + id)?.addEventListener('change', () => {
      const before = inputSettings();
      state.proposedRepeat = before.repeat_capture_id;
      renderControls(spec, before.options);
    });
  }
  if (state.proposedRepeat && spec.controls.includes('repeat_capture_id')
      && byId('f-repeat_capture_id').value !== state.proposedRepeat) {
    const selector = byId('f-repeat_capture_id');
    if ([...selector.options].some(item => item.value === state.proposedRepeat)) {
      selector.value = state.proposedRepeat;
      for (const key of ['return_turn_id', 'second_frame_id']) {
        const old = byId('f-' + key);
        if (!old) continue;
        const repl = document.createDocumentFragment();
        renderField(repl, key, options);
        old.closest('label').replaceWith(repl);
      }
    }
  }
}

function pairs(entries) {
  const dl = element('dl', undefined, 'data-pairs');
  for (const [label, value] of entries) {
    dl.append(element('dt', label), element('dd', formatted(value)));
  }
  return dl;
}

function clearResult() {
  const image = byId('image-layer');
  image.src = '/api/demo-preview.png';
  image.classList.add('wide');
  delete image.dataset.zoom;
  image.alt = 'Synthetic teaching laminate dark-field preview';
  byId('layer-select').replaceChildren(new Option('Attenuation of relative visibility', 'scatter'));
  byId('layer-select').disabled = true;
  byId('reset-view').disabled = true;
  byId('image-caption').textContent = 'Synthetic teaching preview';
  byId('scale-text').textContent = 'Native grid • 146 × 98 pixels';
  byId('scale-min').textContent = '−0.08';
  byId('scale-max').textContent = '1.45';
  byId('scale-bar').firstElementChild.dataset.palette = 'magnitude';
  for (const id of ['downloads', 'receipt', 'point-readout', 'phase-plot', 'pixel-cursor'])
    byId(id).hidden = true;
  byId('layer-stats').replaceChildren(element('p', state.capture ? 'Run the selected measurement to view the native result.' :
    'Open the teaching study or import a phase-turn archive to start.'));
  byId('save').disabled = true;
}

function renderLayer(layerId) {
  const record = state.result.result.layers.find(item => item.id === layerId);
  const id = state.result.id;
  const image = byId('image-layer');
  image.src = '/api/results/' + id + '/layers/' + record.id + '.png';
  image.classList.add('wide');
  delete image.dataset.zoom;
  image.alt = record.title + ' native-grid image';
  byId('pixel-cursor').hidden = true;
  byId('point-readout').hidden = true;
  byId('image-caption').textContent = record.title;
  byId('scale-text').textContent = record.width + ' × ' + record.height + ' native pixels · ' + record.unit;
  byId('scale-min').textContent = formatted(record.display_min);
  byId('scale-max').textContent = formatted(record.display_max);
  byId('scale-bar').firstElementChild.dataset.palette = record.palette;
  const stats = record.statistics;
  byId('layer-stats').replaceChildren(pairs([
    ['Supported pixels', record.pixels_supported], ['Unavailable pixels', record.pixels_unavailable],
    ['Median', stats.median], ['Mean', stats.mean], ['95th percentile', stats.p95],
    ['Range', stats.minimum == null ? '—' : formatted(stats.minimum) + ' to ' + formatted(stats.maximum)],
  ]));
  byId('download-grid').href = '/api/results/' + id + '/pixels/' + record.id + '.csv';
  byId('reset-view').disabled = false;
}

function showSummary(summary) {
  const groups = byId('receipt-tables');
  groups.replaceChildren();
  const skip = new Set(['originals_used']);
  const scalar = Object.entries(summary).filter(([key, value]) => !skip.has(key) &&
    value !== null && typeof value !== 'object');
  if (scalar.length) groups.append(pairs(scalar.map(([key, value]) => [labelKey(key), value])));
  for (const [key, value] of Object.entries(summary)) {
    if (Array.isArray(value) && value.length > 0 && typeof value[0] !== 'object' && value.length <= 12) {
      groups.append(pairs([[labelKey(key), value.join(', ')]]));
    }
    if (value && !Array.isArray(value) && typeof value === 'object') {
      const rows = Object.entries(value).filter(([, v]) => v !== null && typeof v !== 'object');
      if (rows.length) {
        groups.append(element('h3', labelKey(key)));
        groups.append(pairs(rows.slice(0, 7).map(([id, item]) => [labelKey(id), item])));
      }
    }
  }
  byId('receipt-raw').textContent = JSON.stringify(summary, null, 2);
  byId('receipt').hidden = false;
}

function drawPhase(summary) {
  const canvas = byId('phase-plot');
  const sides = [summary.specimen?.steps || [], summary.empty?.steps || []];
  if (!sides[0].length) {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;
  const p = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  p.clearRect(0, 0, W, H);
  p.fillStyle = '#101b24';
  p.fillRect(0, 0, W, H);
  const rows = sides.flat();
  const extents = rows.flatMap(row => [row.value_adu, row.predicted_adu]).filter(Number.isFinite);
  const low = Math.min(...extents, 0);
  const high = Math.max(...extents, 1);
  const minPhase = Math.min(...rows.map(row => row.phase_rad));
  const maxPhase = Math.max(...rows.map(row => row.phase_rad));
  const x = phase => 53 + (phase - minPhase) / (maxPhase - minPhase) * (W - 73);
  const y = count => 20 + (high - count) / (high - low) * (H - 66);
  p.font = '13px sans-serif';
  for (const fraction of [0, .25, .5, .75, 1]) {
    const level = low + (high - low) * fraction;
    p.strokeStyle = '#33444c';
    p.beginPath();
    p.moveTo(53, y(level));
    p.lineTo(W - 20, y(level));
    p.stroke();
    p.fillStyle = '#9eb3b9';
    p.fillText(Math.round(level / 1000) + 'k', 10, y(level) + 4);
  }
  for (const [index, side] of sides.entries()) {
    const color = index ? '#a9d9c6' : '#f6b87b';
    p.strokeStyle = color;
    p.fillStyle = color;
    p.beginPath();
    let active = false;
    for (const row of side.filter(row => Number.isFinite(row.predicted_adu))) {
      const target = [x(row.phase_rad), y(row.predicted_adu)];
      if (active) p.lineTo(...target);
      else p.moveTo(...target);
      active = true;
    }
    p.stroke();
    for (const row of side.filter(row => Number.isFinite(row.value_adu))) {
      p.beginPath();
      p.arc(x(row.phase_rad), y(row.value_adu), 4, 0, Math.PI * 2);
      p.fill();
    }
    p.fillText(index ? 'Empty' : 'Specimen', index ? 155 : 54, H - 12);
  }
  p.fillStyle = '#9eb3b9';
  p.fillText('Phase position (rad)', 298, H - 12);
}

function renderResult() {
  const record = state.result;
  const layers = record.result.layers;
  const chooser = byId('layer-select');
  chooser.replaceChildren(...layers.map(layer => new Option(layer.title, layer.id)));
  chooser.disabled = false;
  renderLayer(layers[0].id);
  showSummary(record.result.summary);
  drawPhase(record.result.summary);
  const capture = '/api/captures/' + record.capture_id;
  const source = '/api/results/' + record.id;
  byId('download-original').href = capture + '/original.zip';
  byId('download-source').href = capture + '/source-packet.zip';
  byId('download-contact').href = capture + '/contact-sheet.zip';
  byId('download-report').href = source + '/report.csv';
  byId('download-analysis').href = source + '/analysis.zip';
  byId('download-evidence').href = source + '/evidence.zip';
  byId('downloads').hidden = false;
  byId('download-evidence').hidden = record.status !== 'saved';
  byId('save').disabled = record.status === 'saved';
}

function clickedPixel(event) {
  const img = byId('image-layer');
  const rect = img.getBoundingClientRect();
  const ratio = img.naturalWidth / img.naturalHeight;
  const width = Math.min(rect.width, rect.height * ratio);
  const height = Math.min(rect.height, rect.width / ratio);
  const selected = [
    Math.floor((event.clientX - (rect.left + (rect.width - width) / 2)) / width * img.naturalWidth),
    Math.floor((event.clientY - (rect.top + (rect.height - height) / 2)) / height * img.naturalHeight),
  ];
  if (!Number.isFinite(selected[0]) || selected[0] < 0 || selected[0] >= img.naturalWidth ||
      selected[1] < 0 || selected[1] >= img.naturalHeight) return null;
  return selected;
}

async function run() {
  return withBusy(async () => {
    const settings = inputSettings();
    say('Reading native phase originals…');
    state.result = await api('/api/results', 'POST', {
      capture_id: state.capture.id, operation: state.operation, ...settings,
    });
    renderResult();
    say(state.result.status === 'saved' ? 'Opened the saved result for these settings.' : 'Measurement ready.');
  });
}

function openSave() {
  if (!state.result) return;
  byId('saved-label').value = activeOperation().title;
  byId('saved-notes').value = '';
  say('', false, 'save-message');
  byId('save-dialog').showModal();
}

function bind() {
  byId('open-demo').addEventListener('click', () => withBusy(async () => {
    say('Loading independently recorded synthetic phase series…');
    const loaded = await api('/api/captures/demo', 'POST', {revision: 'both'});
    state.result = null;
    applyCatalog(loaded.library, loaded.captures[0].id);
    await api('/api/captures/' + state.capture.id);
    say('Primary and independent teaching acquisitions are ready.');
    clearResult();
  }));
  byId('capture-select').addEventListener('change', event => {
    state.result = null;
    state.picked = null;
    state.proposedRepeat = null;
    state.capture = state.catalog.captures.find(item => item.id === event.currentTarget.value) || null;
    clearResult();
    renderHead();
  });
  byId('run').addEventListener('click', run);
  byId('layer-select').addEventListener('change', event => renderLayer(event.currentTarget.value));
  byId('save').addEventListener('click', openSave);
  byId('open-import').addEventListener('click', () => byId('import-dialog').showModal());
  byId('close-import').addEventListener('click', () => byId('import-dialog').close());
  byId('close-save').addEventListener('click', () => byId('save-dialog').close());
  byId('reset-view').addEventListener('click', () => {
    delete byId('image-layer').dataset.zoom;
    byId('pixel-cursor').hidden = true;
  });
  byId('image-layer').addEventListener('dblclick', () => {
    if (!state.result) return;
    const image = byId('image-layer');
    image.dataset.zoom = image.dataset.zoom === 'true' ? 'false' : 'true';
    byId('pixel-cursor').hidden = true;
  });
  byId('image-layer').addEventListener('click', async event => {
    if (!state.result) return;
    const point = clickedPixel(event);
    if (!point) return;
    state.picked = point;
    if (byId('f-point')) byId('f-point').value = point.join(', ');
    const cursor = byId('pixel-cursor');
    cursor.style.left = event.clientX + 'px';
    cursor.style.top = event.clientY + 'px';
    cursor.hidden = false;
    try {
      const identity = state.result.id;
      const result = await api('/api/results/' + identity + '/point?column=' + point[0] + '&row=' + point[1]);
      if (state.result?.id !== identity) return;
      const named = result.measurements[byId('layer-select').value];
      const value = named.value === null ? 'Unavailable' : formatted(named.value) + ' ' + named.unit;
      const pane = byId('point-readout');
      pane.replaceChildren(element('h3', 'Native pixel (' + point.join(', ') + ')'),
        pairs([['X (mm)', result.x_mm], ['Y (mm)', result.y_mm], ['Layer value', value]]));
      if (named.reasons.length) pane.append(element('p', named.reasons.join(' · ')));
      pane.hidden = false;
    } catch (error) {
      say(error.message, true);
    }
  });
  byId('save-form').addEventListener('submit', event => {
    event.preventDefault();
    withBusy(async () => {
      state.result = await api('/api/results/' + state.result.id + '/save', 'POST', {
        label: byId('saved-label').value, notes: byId('saved-notes').value,
      });
      applyCatalog(state.result.library, state.result.capture_id);
      renderResult();
      byId('save-dialog').close();
      say('Measurement saved with its original acquisition hashes.');
    }, 'save-message');
  });
  byId('import-form').addEventListener('submit', event => {
    event.preventDefault();
    withBusy(async () => {
      const mode = byId('import-mode').value;
      const endpoints = {capture: '/api/captures', source: '/api/intake/import', archive: '/api/exchange/restore'};
      const form = new FormData();
      form.append('file', byId('upload').files[0]);
      const loaded = await api(endpoints[mode], 'POST', form);
      state.result = loaded.saved ? await api('/api/results/' + loaded.saved.id) : null;
      if (state.result) state.operation = state.result.operation;
      const catalog = await api('/api/library');
      applyCatalog(catalog, loaded.capture?.id || state.result?.capture_id);
      if (state.result) renderResult();
      else clearResult();
      byId('import-dialog').close();
      byId('import-form').reset();
      say('Validated and imported the archive.');
    }, 'import-message');
  });
  byId('replay').addEventListener('click', () => withBusy(async () => {
    const receipt = await api('/api/results/' + state.result.id + '/replay', 'POST', {});
    say(receipt.ok ? 'Replay matched the native values, flags and original hashes.' : 'Replay did not match the saved evidence.',
      !receipt.ok);
  }));
}

async function load() {
  bind();
  try {
    const library = await api('/api/library');
    applyCatalog(library, library.captures[0]?.id);
  } catch (error) {
    say(error.message, true);
  }
}
load();
