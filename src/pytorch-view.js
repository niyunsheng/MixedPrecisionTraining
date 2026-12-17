import { icon } from './icons.js';
import { total } from './precision.js';
import { operations } from './matmul.js';

function python(source) {
  const escaped = source.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
  const tokens = /#[^\n]*|"[^"\n]*"|\b(?:import|def|return|for|in|if|or|None|False|True|assert)\b|\b(?:bf16|fp32|bfloat16|float32|float16|float[48]_\w+|int8)\b|\b[\w]+(?=\()/g;
  return escaped.replace(tokens, word => {
    const kind = word.startsWith('#') ? 'comment' : word.startsWith('"') ? 'string' :
      /^(bf16|fp32|float|bfloat|int8)/.test(word) ? 'dtype' :
      /^(import|def|return|for|in|if|or|None|False|True|assert)$/.test(word) ? 'keyword' : 'call';
    return `<span class="py-${kind}">${word}</span>`;
  });
}

function scriptBlock(script, scope, product, notes) {
  const active = product && operations[product].out.toLowerCase() + ' = ';
  const lines = script.split('\n').map(line => active && line.startsWith(active)
    ? `<mark>${python(line)}</mark>` : python(line));
  return `<div class="python-source"><pre tabindex="0" aria-label="${scope}"><code>${lines.join('\n')}</code></pre>${notes ? `<p class="code-note">${notes.join(' ')}</p>` : ''}</div>`;
}

export function inlineCode(side, example, label, product) {
  const { script, filename, notes = [] } = example;
  const scope = side === 'training' ? 'training step' : 'matrix multiplications';
  return `<section class="card inline-code" id="${side}-code" aria-label="PyTorch ${scope}">
    <div class="script-bar">
      <h2>${icon('code',17)}PyTorch</h2>
      <span class="script-label">${label}</span>
      <a class="square" aria-label="Download ${scope} script" title="Download ${filename}"
        href="data:text/x-python;charset=utf-8,${encodeURIComponent(script)}" download="${filename}">${icon('download',17)}</a>
      ${side === 'training' ? `<button class="square" data-kernel="pytorch" aria-label="Expand training script" title="Expand training script">${icon('expand',16)}</button>` : ''}
      <button class="button" data-action="copyCode" aria-live="polite">${icon('copy',15)}Copy script</button>
    </div>
    ${scriptBlock(script, scope, product, notes)}
  </section>`;
}

export function pytorchPanel(config, { script, filename }) {
  return `<div class="code-toolbar">
      <span>One linear layer · ${total(config)} B/param</span>
      <a class="button" href="data:text/x-python;charset=utf-8,${encodeURIComponent(script)}" download="${filename}">${icon('download',16)}Download .py</a>
      <button class="button primary" data-action="copyCode" aria-live="polite">${icon('copy',16)}Copy script</button>
    </div>
    ${scriptBlock(script, 'One training step')}
    <p class="code-note">Run with PyTorch. The script uses synthetic inputs. Only persistent tensors count toward B/param.</p>`;
}
