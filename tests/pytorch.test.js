import test from 'node:test';
import assert from 'node:assert/strict';
import { pipelines, trainingExample } from '../src/training.js';
import { inlineCode, pytorchPanel } from '../src/pytorch-view.js';
import { formats, matmulExample, matmulKernel } from '../src/matmul.js';

test('each view displays its entire downloadable script in one code block', () => {
  function check(html, script) {
    assert.doesNotMatch(html, /<details|<summary|Setup and helpers/);
    const blocks = [...html.matchAll(/<code>([\s\S]*?)<\/code>/g)];
    assert.equal(blocks.length, 1);
    const visible = blocks[0][1].replace(/<[^>]+>/g, '')
      .replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');
    assert.equal(visible, script);
    assert.equal(decodeURIComponent(html.match(/charset=utf-8,([^"]+)/)[1]), script);
  }
  for (const p of pipelines) {
    const example = trainingExample(p);
    check(inlineCode('training', example, p.name), example.script);
    check(pytorchPanel(p.config, example), example.script);
  }
  for (const format of Object.keys(formats)) {
    for (const qat of format === 'bf16' ? ['real'] : ['real', 'fake']) {
      const example = matmulExample(format, qat);
      check(inlineCode('matmul', example, matmulKernel({ format, product: 'wgrad', qat }), 'wgrad'), example.script);
    }
  }
});
