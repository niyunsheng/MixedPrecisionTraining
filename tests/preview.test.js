import assert from 'node:assert/strict';
import test from 'node:test';
import { Script } from 'node:vm';
import { buildPage } from '../scripts/page.js';

const html = await buildPage();

test('the local preview has a classic inline script and no external assets', () => {
  assert.doesNotMatch(html, /<script[^>]*\b(?:src|type)=|<link rel="stylesheet"/);
  assert.match(html, /<img src="data:image\/svg\+xml;base64,/);
  assert.match(html, /<style>[\s\S]*\.flowchart/);
  const scripts = [...html.matchAll(/<script>([\s\S]+?)<\/script>/g)];
  assert.equal(scripts.length, 1);
  assert.doesNotThrow(() => new Script(scripts[0][1]));
});

test('the static preview shows only the default 16 B/param pipeline', () => {
  const [, main] = html.match(/<main[^>]*>([\s\S]*?)<\/main>/);
  assert.match(main, /<h2>Training pipeline<\/h2>\s*<h1>FP32 storage \+ AdamW · 16 B\/param<\/h1>/);
  assert.match(main, /temporary BF16 weight/);
  assert.doesNotMatch(main, /data-op=|aria-haspopup|<table|SmolLM2/);
  assert.match(main, /m̂ ←/);
  assert.match(main, /v̂ ←/);
  assert.doesNotMatch(html, /Memory breakdown|data-action="(?:guide|compare|explore)"/);
  assert.match(main, /viewBox="0 0 1200 408"/);
  assert.match(main, /viewBox="0 0 416 944"/);
  assert.doesNotMatch(main, /null|undefined|NaN/);
});

test('the published bundle contains only the two home panels and their dialogs', () => {
  assert.match(html, /Training pipeline/);
  assert.match(html, /Compute precision/);
  assert.doesNotMatch(html, /model-detail|data-profile=|data-gemm=|Training presets|Pipeline GEMMs|DeepSeek-V3|SmolLM2|Hybrid FP8/);
});
