import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';
import { total } from '../src/precision.js';
import { diagram } from '../src/flow.js';
import { pipelines } from '../src/training.js';

// Keep the numbers and diagram visible in viewers that disable JavaScript.
function staticPreview() {
  const [initial] = pipelines;
  return `<section class="card static-preview">
    <h2>Training pipeline</h2>
    <h1>${initial.name} · ${total(initial.config)} B/param</h1>
    <p>The master weight, gradient and both AdamW moments use FP32. The linear layer uses a temporary BF16 weight. Enable JavaScript to change precision and optimizer.</p>
    <div class="viewport" inert>
      <div class="wide">${diagram(initial.config)}</div>
      <div class="narrow">${diagram(initial.config, true)}</div>
    </div>
  </section>`;
}

export async function buildPage() {
  const [template, css, icon, bundle] = await Promise.all([
    readFile('src/index.html', 'utf8'),
    readFile('src/style.css', 'utf8'),
    readFile('src/icon.svg'),
    build({ entryPoints: ['src/app.js'], bundle: true, format: 'iife', target: 'es2020', write: false }),
  ]);
  return template
    .replaceAll('./icon.svg', `data:image/svg+xml;base64,${icon.toString('base64')}`)
    .replace('<link rel="stylesheet" href="./style.css">', () => `<style>${css}</style>`)
    .replace('<!-- static-preview -->', staticPreview)
    .replace('<script type="module" src="./app.js"></script>', () => `<script>${bundle.outputFiles[0].text}</script>`);
}
