import assert from 'node:assert/strict';
import test from 'node:test';
import { readSelection, selectionUrl } from '../src/links.js';
import { formats, operations } from '../src/matmul.js';
import { pipelines } from '../src/training.js';

const home = 'https://example.com/MixedPrecisionTraining/';

test('old model and GEMM links return to the default page without opening a dialog', () => {
  for (const query of [
    'profile=megatron&op=pytorch',
    'profile=deepseek-v3&op=pytorch',
    'profile=hybrid-fp8-muon&op=pytorch',
    'profile=deepseek-v4&op=dgrad',
    'gemm=per-row&op=pytorch',
    'gemm=fp32&engine=tensor&out=fp32',
  ]) {
    const selection = readSelection(query);
    assert.deepEqual(selection, readSelection(''));
    assert.equal(selectionUrl(home + '?' + query, selection, false), home);
  }
});

test('shared links restore both panels and the active mobile tab', () => {
  for (const pipeline of pipelines) for (const format of Object.keys(formats)) {
    for (const product of Object.keys(operations)) for (const computeTab of [false, true]) {
      const selection = { pipeline, matmul: { format, product }, computeTab, showCode: false };
      const link = new URL(selectionUrl(home, selection, true));
      assert.deepEqual(readSelection(link.search), selection);
    }
  }
});

test('the home page still supports expanded training scripts and product links', () => {
  const query = '?training=full&optimizer=Muon&op=pytorch';
  const selection = readSelection(query);
  assert.equal(selection.showCode, true);
  assert.equal(selectionUrl(home, selection, false), home + query);
  assert.equal(readSelection('?matmul=mxfp8').computeTab, true);
  assert.equal(readSelection('?op=wgrad').matmul.product, 'wgrad');
});
