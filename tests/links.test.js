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
      for (const qat of format === 'bf16' ? ['real'] : ['real', 'fake']) {
        const selection = { pipeline, matmul: { format, product, qat }, computeTab, showCode: false };
        const link = new URL(selectionUrl(home, selection, true));
        assert.deepEqual(readSelection(link.search), selection);
      }
    }
  }
});

test('only fake quantized products add a QAT setting to shared links', () => {
  for (const query of ['?matmul=mxfp8', '?matmul=nvfp4&product=wgrad', '?matmul=w4a8']) {
    const selection = readSelection(query);
    assert.equal(selection.matmul.qat, 'real');
    assert.equal(selectionUrl(home, selection, false), home + query);
  }
  const fake = readSelection('?matmul=w4a8&qat=fake&product=dgrad');
  assert.equal(fake.computeTab, true);
  assert.equal(selectionUrl(home, fake, false), home + '?matmul=w4a8&qat=fake&product=dgrad');
  fake.matmul.format = 'bf16';
  assert.equal(selectionUrl(home, fake, false), home + '?product=dgrad');
  assert.equal(readSelection('?matmul=bf16&qat=fake').matmul.qat, 'real');
  assert.equal(readSelection('?matmul=w4a8&qat=constructor').matmul.qat, 'real');
});

test('the home page still supports expanded training scripts and product links', () => {
  const query = '?training=full&optimizer=Muon&op=pytorch';
  const selection = readSelection(query);
  assert.equal(selection.showCode, true);
  assert.equal(selectionUrl(home, selection, false), home + query);
  assert.equal(readSelection('?matmul=mxfp8').computeTab, true);
  assert.equal(readSelection('?op=wgrad').matmul.product, 'wgrad');
});
