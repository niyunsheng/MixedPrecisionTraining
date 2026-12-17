import { allocations, categories, total } from './precision.js';
import { diagram } from './flow.js';
import { icon } from './icons.js';
import { inlineCode, pytorchPanel } from './pytorch-view.js';
import { matmulExample, matmulKernel } from './matmul.js';
import { gpuSupport, matmulDiagram, matmulDimensions, matmulFoot, matmulFormula, matmulPanel } from './matmul-view.js';
import { pipelineHeading, trainingExample, trainingProfile } from './training.js';
import { readSelection, selectionUrl } from './links.js';

const $ = selector => document.querySelector(selector);
const portrait = matchMedia('(max-width: 740px)');
const singleColumn = matchMedia('(max-width: 1000px)');
const selection = readSelection(location.search);
const { matmul } = selection;
const scriptOffsets = new Map();
let pinned = null;
let zoom = 1;
let noticeTimeout;

const currentDiagram = () => diagram(selection.pipeline.config, portrait.matches);
const trainingCode = () => inlineCode('training', trainingExample(selection.pipeline), selection.pipeline.name);
const matmulCode = () => inlineCode('matmul', matmulExample(matmul.format, matmul.qat),
  matmulKernel(matmul), matmul.product);
const currentScript = () => $('#matmul-code a[download]').download;
const reference = (name, url) =>
  `<a class="out" href="${url}" target="_blank" rel="noopener noreferrer">${name} ${icon('external',15)}</a>`;
const configurationUrl = () => selectionUrl(location.href, selection, singleColumn.matches);

function syncUrl() {
  if (!['http:', 'https:'].includes(location.protocol)) return;
  const href = configurationUrl();
  if (href === location.href) return;
  try {
    history.replaceState(null, '', href);
  } catch (error) {
    // Sandboxed previews may allow rendering but deny history changes.
    if (error.name !== 'SecurityError') throw error;
  }
}

function header() {
  const tabs = singleColumn.matches;
  const showCompute = tabs && selection.computeTab;
  $('#main').classList.toggle('show-compute', showCompute);
  $('#views').innerHTML = tabs ? `
    <button data-action="trainingTab" aria-pressed="${!showCompute}">${icon('training')}Training</button>
    <button data-action="compute" aria-pressed="${showCompute}">${icon('matrix')}Compute</button>` : '';
}

function memory() {
  const { config } = selection.pipeline;
  const parts = allocations(config);
  const short = { master: 'Master W', grad: 'Main grad', m: 'Momentum', v: '2nd moment' };
  return `<section class="memory" aria-labelledby="memory-title">
    <div class="memory-total">
      <h3 id="memory-title">Parameter memory</h3>
      <div class="total"><strong>${total(config)}</strong><span>B/param</span></div>
    </div>
    <div class="breakdown">
      <div class="bar" aria-hidden="true">${parts.map(({ key, size }) =>
        `<span class="segment ${key}" data-key="${key}">${'<i></i>'.repeat(size)}</span>`
      ).join('')}</div>
      <div class="legend">${parts.map(({ key, size }) =>
        `<button data-key="${key}" class="${key}" aria-pressed="false" title="${categories[key]}"><i class="dot"></i>${short[key]} <b>${size} B</b></button>`
      ).join('')}</div>
    </div>
  </section>`;
}

function stepPanel() {
  const btn = (action, text, symbol) =>
    `<button class="square" data-action="${action}" aria-label="${text}" title="${text}">${icon(symbol,17)}</button>`;
  const zoomTools = `<div class="zoom">
    ${btn('minus','Zoom out','minus')}
    <button data-action="fit" id="zoom-level" title="Fit diagram">100%</button>
    ${btn('plus','Zoom in','plus')}
    ${btn('expand','Expand diagram','expand')}
  </div>`;
  return `<section class="card step" id="step" aria-labelledby="flow-title">
    ${pipelineHeading(selection.pipeline.config)}
    ${memory()}
    <div class="viewport" tabindex="0" role="region" aria-labelledby="flow-title">
      ${currentDiagram()}
    </div>
    <div class="inspector">
      ${icon('info',17)}<div id="explanation" aria-live="polite"></div>
      <button data-action="clear" aria-label="Clear selection" hidden>${icon('close')}</button>
        ${zoomTools}
    </div>
  </section>`;
}

function description() {
  const { config } = selection.pipeline;
  const parts = allocations(config);
  const counts = [...new Set(parts.map(p => p.dtype))].map(dtype =>
    `${parts.filter(p => p.dtype === dtype).length} × ${dtype}`);
  const note = config.weight === 'temporary' ? 'Temporary BF16 weight' : 'Shared BF16 weight';
  return `<b>${counts.join(' + ')}</b> · ${note}`;
}

function tensorNote(key) {
  const { config } = selection.pipeline;
  const { dtype, size } = allocations(config).find(item => item.key === key);
  const notes = {
    master: config.weight === 'temporary' ? 'FWD and BWD use a BF16 cast.' : 'Also used as the model weight.',
    grad: config.training === 'bf16-state' ? 'The optimizer reads a BF16 cast.' : 'Accumulated weight gradient.',
    m: config.optimizer === 'Muon' ? 'Muon’s only momentum buffer.' : 'First moment of the gradient.',
    v: 'Mean of squared gradients.',
  };
  return `<b>${categories[key]} · ${dtype} · ${size} B</b> &nbsp;${notes[key]}`;
}

function highlight(key = pinned) {
  document.querySelectorAll('[data-key]').forEach(el => {
    el.classList.toggle('highlight', el.dataset.key === key);
    el.classList.toggle('muted', Boolean(key && el.dataset.key !== key));
    if (el.matches('button')) el.setAttribute('aria-pressed', el.dataset.key === pinned);
  });
  $('[data-action="clear"]').hidden = !pinned;
  $('#explanation').innerHTML = key ? tensorNote(key) : description();
}

function showDialog(title, body, code = false) {
  const modal = $('#modal');
  modal.classList.toggle('code-modal', code);
  modal.innerHTML = `<div class="dialog-title">
    <h2 id="modal-title">${title}</h2>
    <button class="square" data-action="close" aria-label="Close">${icon('close',21)}</button>
    </div><div class="dialog-body">${body}</div>`;
  if (!modal.open) modal.showModal();
  modal.scrollTop = 0;
}

function expandCode() {
  selection.showCode = true;
  const { pipeline } = selection;
  showDialog(`PyTorch <span>${pipeline.name}</span>`, pytorchPanel(pipeline.config, trainingExample(pipeline)), true);
  syncUrl();
}

$('#modal').addEventListener('close', () => {
  if (!selection.showCode) return;
  selection.showCode = false;
  syncUrl();
});

function selectTraining(choice) {
  if (selection.pipeline === choice) return;
  const scriptTop = $('#training-code .python-source').scrollTop;
  selection.pipeline = choice;
  const { config } = choice;
  selection.computeTab = false;
  pinned = null;

  // Keep the controls and viewport in place, including zoom and expanded view.
  for (const button of document.querySelectorAll('#step [data-training], #step [data-optimizer]')) {
    const { training, optimizer } = button.dataset;
    button.setAttribute('aria-pressed', training ? training === config.training : optimizer === config.optimizer);
  }
  $('#step .memory').outerHTML = memory();
  $('.viewport').innerHTML = currentDiagram();
  $('#training-code').outerHTML = trainingCode();
  $('#training-code .python-source').scrollTop = scriptTop;
  resizeFlow();
  highlight();
  syncUrl();
}

function selectMatmul(button) {
  if (button.getAttribute('aria-pressed') === 'true') return;
  const { matmul: format, product, qat } = button.dataset;
  scriptOffsets.set(currentScript(), $('#matmul-code .python-source').scrollTop);
  if (format) {
    matmul.format = format;
    $('.qat-options').hidden = format === 'bf16';
  }
  if (qat) matmul.qat = qat;
  if (product) {
    matmul.product = product;
    $('.matmul-dimensions').innerHTML = matmulDimensions(product);
  }
  button.parentElement.querySelector('[aria-pressed="true"]').setAttribute('aria-pressed', 'false');
  button.setAttribute('aria-pressed', 'true');
  $('.matmul-toolbar .math').textContent = matmulFormula(matmul);
  $('.matmul-canvas').innerHTML = matmulDiagram(matmul);
  $('.matmul-foot').innerHTML = matmulFoot(matmul);
  $('#matmul-code').outerHTML = matmulCode();
  $('#matmul-code .python-source').scrollTop = scriptOffsets.get(currentScript()) ?? 0;
  syncUrl();
}

function resizeFlow() {
  const chart = $('.flowchart');
  chart.style.width = portrait.matches ? `min(${zoom * 100}%, ${zoom * 466}px)` : `${zoom * 100}%`;
  chart.style.marginInline = 'auto';
  chart.parentNode.classList.toggle('zoomed', zoom > 1);
  $('#zoom-level').textContent = Math.round(zoom * 100) + '%';
  $('[data-action="minus"]').disabled = zoom <= 0.75;
  $('[data-action="plus"]').disabled = zoom >= 2;
}

function expandFlow() {
  const expanded = document.body.classList.toggle('expanded');
  const btn = $('[data-action="expand"]');
  btn.innerHTML = icon(expanded ? 'collapse' : 'expand');
  btn.title = expanded ? 'Exit expanded view' : 'Expand diagram';
  btn.setAttribute('aria-label',btn.title);
  zoom = 1;
  resizeFlow();
}

async function share() {
  const href = configurationUrl();
  try {
    await navigator.clipboard.writeText(href);
    const notice = $('#notice');
    notice.textContent = 'Link copied';
    notice.hidden = false;
    clearTimeout(noticeTimeout);
    noticeTimeout = setTimeout(() => { notice.hidden = true; }, 1800);
  } catch {
    showDialog('Copy link', '<input id="url" readonly aria-label="URL">');
    $('#url').value = href;
    $('#url').select();
  }
}

async function copyCode(button) {
  const panel = button.closest('.inline-code, #modal');
  const code = panel.querySelector('.python-source code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    button.innerHTML = icon('check',16) + 'Copied';
    setTimeout(() => { button.innerHTML = icon('copy',16) + 'Copy script'; }, 1800);
  } catch {
    // Some offline viewers disable clipboard access. Select the entire script instead.
    code.closest('pre').focus({ preventScroll: true });
    window.getSelection().selectAllChildren(code);
    panel.querySelector('.code-note').textContent = 'The full script is selected. Use your keyboard’s Copy command.';
  }
}

function showPanel(compute) {
  selection.computeTab = compute;
  header();
  syncUrl();
}

const actions = {
  support: () => showDialog('GPU support for compute precision', gpuSupport(reference)),
  trainingTab: () => showPanel(false),
  compute: () => showPanel(true),
  clear: () => { pinned = null; highlight(); },
  close: () => $('#modal').close(),
  minus: () => { zoom -= 0.25; resizeFlow(); },
  plus: () => { zoom += 0.25; resizeFlow(); },
  fit: () => { zoom = 1; resizeFlow(); $('.viewport').scrollTo(0,0); },
  expand: expandFlow, share, copyCode,
};

document.addEventListener('click', e => {
  if (e.target === $('#modal')) {
    const { left, right, top, bottom } = e.target.getBoundingClientRect();
    if (e.clientX < left || e.clientX > right || e.clientY < top || e.clientY > bottom) $('#modal').close();
    return;
  }
  const control = e.target.closest('button,.memory [data-key]');
  if (!control) return;
  const { action, key, training, optimizer, kernel } = control.dataset;
  if (training || optimizer) {
    const { config } = selection.pipeline;
    return selectTraining(trainingProfile(training ?? config.training, optimizer ?? config.optimizer));
  }
  if (control.dataset.matmul || control.dataset.product || control.dataset.qat) return selectMatmul(control);
  if (action) return actions[action](control);
  if (kernel === 'pytorch') return expandCode();
  if (key) {
    pinned = pinned === key ? null : key;
    highlight();
  }
});

document.addEventListener('keydown', e => {
  if ($('#modal').open || e.key !== 'Escape') return;
  if (pinned) actions.clear();
  else if (document.body.classList.contains('expanded')) expandFlow();
});

document.addEventListener('pointerover', e => {
  if (!pinned && e.pointerType === 'mouse') {
    const key = e.target.closest('[data-key]')?.dataset.key;
    if (key && key !== e.relatedTarget?.closest?.('[data-key]')?.dataset.key) highlight(key);
  }
});
document.addEventListener('pointerout', e => {
  if (!pinned && e.target.closest('[data-key]') && !e.relatedTarget?.closest?.('[data-key]')) highlight();
});
portrait.addEventListener?.('change', () => {
  $('.viewport').innerHTML = currentDiagram();
  resizeFlow();
  highlight();
});
singleColumn.addEventListener?.('change', () => { header(); syncUrl(); });

header();
$('#actions').insertAdjacentHTML('afterbegin', `
  <button class="button" data-action="share" aria-label="Copy link">${icon('link')}<span>Copy link</span></button>`);
$('#main').innerHTML = `<div class="training-grid">
  <div class="training-side">${stepPanel()}</div>${matmulPanel(matmul)}
  ${trainingCode()}${matmulCode()}
</div>`;
highlight();
resizeFlow();
if (selection.showCode) expandCode();
else syncUrl();
