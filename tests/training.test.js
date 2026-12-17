import test from 'node:test';
import assert from 'node:assert/strict';
import { allocations, total } from '../src/precision.js';
import { diagram } from '../src/flow.js';
import { inlineCode } from '../src/pytorch-view.js';
import { pipelines, pipelineHeading, trainingProfile, trainingExample } from '../src/training.js';

const expected = {
  mixed: { master: 'FP32', state: 'FP32', AdamW: 16, Muon: 12 },
  'bf16-state': { master: 'FP32', state: 'BF16', AdamW: 12, Muon: 10 },
  full: { master: 'BF16', state: 'BF16', AdamW: 8, Muon: 6 },
};

test('the default pipeline keeps four FP32 tensors and casts the weight temporarily', () => {
  const preset = trainingProfile();
  assert.equal(preset, pipelines[0]);
  assert.equal(preset, trainingProfile('invalid', 'unsupported'));
  assert.equal(total(preset.config), 16);
  assert.equal(preset.config.weight, 'temporary');
  assert.equal(pipelines.length, 6);
  assert.equal(new Set(pipelines.map(p => p.id)).size, 6);
});

test('all three precision choices match the selected optimizer, storage and script', () => {
  for (const p of pipelines) {
    const { training, optimizer } = p.config;
    const adam = optimizer === 'AdamW';
    const { master, state } = expected[training];
    const size = expected[training][optimizer];
    assert.equal(trainingProfile(training, optimizer.toLowerCase()), p);
    const heading = pipelineHeading(p.config);
    assert.ok(heading.includes(`data-training="${training}" aria-pressed="true"`));
    assert.ok(heading.includes(`data-optimizer="${optimizer}" aria-pressed="true"`));
    assert.equal(heading.match(/data-training=/g).length, 3);
    assert.ok(heading.includes(`Master weight ${master}, gradient ${master}, optimizer state ${state}`));
    assert.equal(heading.match(/aria-pressed="true"/g).length, 2);
    assert.equal(total(p.config), size);
    const parts = allocations(p.config);
    assert.deepEqual(parts.map(t => t.key), adam ? ['master', 'grad', 'm', 'v'] : ['master', 'grad', 'm']);
    assert.deepEqual(parts.map(t => t.dtype), adam ? [master, master, state, state] : [master, master, state]);
    const example = trainingExample(p);
    assert.ok(example.script.includes(`assert bytes_per_param == ${size}`));
    assert.equal(example.script.includes('master.bfloat16()'), master === 'FP32');
    assert.ok(inlineCode('training', example, p.name).includes(encodeURIComponent(example.script)));
  }
});

test('all six scripts implement the selected optimizer and only cast across dtype boundaries', () => {
  for (const p of pipelines) {
    const { script } = trainingExample(p);
    const { master, state } = expected[p.config.training];
    const adam = p.config.optimizer === 'AdamW';
    const cast = master !== state;
    const dtype = state === 'FP32' ? 'torch.float32' : 'torch.bfloat16';
    assert.doesNotMatch(script, /torch\.optim|optimizer\.step|master\.grad\s*=|undefined/);
    assert.ok(script.includes(`m = torch.zeros_like(master, dtype=${dtype})`));
    assert.equal(script.includes('g = master.grad.bfloat16()'), cast);
    assert.equal(script.includes('g = master.grad\n'), !cast);
    assert.equal(script.includes('v = torch.zeros_like(m)'), adam);
    if (adam) {
      assert.match(script, /@torch\.no_grad\(\)\ndef adamw_step\(/);
      assert.ok(script.includes('adamw_step(master, m, v, step=1)'));
      assert.ok(script.includes('m.lerp_(g, 1 - beta1)'));
      assert.ok(script.includes('v.mul_(beta2).addcmul_(g, g, value=1 - beta2)'));
      assert.ok(script.includes(`m_hat = m${cast ? '.float()' : ''} / (1 - beta1**step)`));
      assert.ok(script.includes(`v_hat = v${cast ? '.float()' : ''} / (1 - beta2**step)`));
      assert.ok(script.includes('addcdiv_(m_hat, v_hat.sqrt() + 1e-8, value=-lr)'));
      assert.doesNotMatch(script, /muon_step/);
    } else {
      assert.match(script, /@torch\.no_grad\(\)\ndef muon_step\(/);
      assert.ok(script.includes('muon_step(master, m)'));
      assert.ok(script.includes('m.lerp_(g, 1 - mu)'));
      assert.ok(script.includes('u = g.lerp(m, mu)'));
      assert.ok(script.includes('for _ in range(5):'));
      assert.ok(script.includes(`add_(u${cast ? '.float()' : ''}, alpha=-lr)`));
      assert.doesNotMatch(script, /adamw_step/);
    }
  }
});

test('the pipeline shows all three operations inline with no detail buttons', () => {
  for (const { config } of pipelines) for (const portrait of [false, true]) {
    const svg = diagram(config, portrait);
    const keys = [...svg.matchAll(/data-key="(\w+)"/g)].map(m => m[1]);
    assert.deepEqual(keys.sort(), allocations(config).map(t => t.key).sort());
    assert.match(svg, />FWD</);
    assert.match(svg, />BWD</);
    assert.doesNotMatch(svg, /data-op=|role="button"|interactive|aria-haspopup|open-compute|undefined|NaN/);
    assert.ok(svg.includes(`>${config.optimizer} update<`));
    assert.ok(svg.includes(`>${config.m} state<`));
    if (config.optimizer === 'AdamW') {
      assert.match(svg, /m̂ ←/);
      assert.match(svg, /v̂ ←/);
      assert.equal((svg.match(/class="fraction"/g) ?? []).length, 3);
      for (const index of [1, 2]) {
        assert.ok(svg.includes(`>${index}</tspan><tspan`));
      }
      assert.equal((svg.match(/baseline-shift="\.55em">t<\/tspan>/g) ?? []).length, 2);
      assert.match(svg, /√v̂ \+ ε/);
    } else {
      assert.match(svg, /G ← μm/);
      assert.match(svg, /U ← Newton–Schulz<tspan[^>]*>5<\/tspan>\(G\)/);
      assert.match(svg, /W ← \(1 − ηλ\)W − η′U/);
    }
    assert.equal(svg.includes('>Cast<'), config.training !== 'full');
    assert.equal(svg.includes('>To FP32<'), config.training !== 'full');
    assert.equal(svg.includes('>To BF16<'), config.training === 'bf16-state');
    if (config.training === 'bf16-state') assert.equal(svg.match(/>To FP32</g).length, 2);
    if (config.training === 'full') assert.doesNotMatch(svg, /FP32|>Reuse</);
  }
});

test('changing storage or optimizer keeps shared blocks at the same position and scale', () => {
  for (const portrait of [false, true]) {
    const boxes = new Map();
    for (const { id, config } of pipelines) {
      const svg = diagram(config, portrait);
      assert.equal(svg.match(/viewBox="([^"]+)"/)[1], portrait ? '0 0 416 944' : '0 0 1200 408');
      const keys = [];
      for (const [, kind, attrs, pos, body] of svg.matchAll(/<g class="(stored|temporary|operator)([^>]+)transform="translate\(([^)]+)\)">([\s\S]*?)<\/g>/g)) {
        const key = kind === 'stored' ? attrs.match(/data-key="(\w+)"/)[1]
          : kind === 'operator' ? 'step' + attrs.match(/data-steps="(\d)"/)[1]
          : body.match(/class="math"[^>]*>(\w+)</)[1];
        const [, width, height] = body.match(/class="tile" width="(\d+)" height="(\d+)"/);
        if (!boxes.has(key)) boxes.set(key, [pos, width, height]);
        assert.deepEqual([pos, width, height], boxes.get(key), `${id} moved ${key}`);
        keys.push(key);
      }
      const expectedKeys = ['master', 'grad', 'm', 'X', 'Y', 'dX', 'dY', 'step1', 'step2', 'step3'];
      if (config.optimizer === 'AdamW') expectedKeys.push('v');
      if (config.training !== 'full') expectedKeys.push('W', 'dW');
      assert.deepEqual(keys.sort(), expectedKeys.sort());
    }
  }
});
