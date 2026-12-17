import assert from 'node:assert/strict';
import test from 'node:test';
import { formats, matmulExample, operations, readMatmul } from '../src/matmul.js';
import { matmulPanel } from '../src/matmul-view.js';
import { inlineCode } from '../src/pytorch-view.js';

test('matrix selection accepts only supported products and formats', () => {
  const params = new URLSearchParams();
  assert.deepEqual(readMatmul(params), { format: 'bf16', product: 'fwd' });
  for (const format of Object.keys(formats)) for (const product of Object.keys(operations)) {
    params.set('matmul', format);
    params.set('product', product);
    assert.deepEqual(readMatmul(params), { format, product });
  }
  for (const bad of ['unknown', 'constructor', '__proto__', 'fp32']) {
    params.set('matmul', bad);
    params.set('product', bad);
    assert.deepEqual(readMatmul(params), { format: 'bf16', product: 'fwd' });
  }
});

test('every diagram traces the correct BF16 product and highlights the corresponding PyTorch call', () => {
  const shapes = {
    fwd: ['M × K', 'K × N', 'M × N'],
    dgrad: ['M × N', 'N × K', 'M × K'],
    wgrad: ['N × M', 'M × K', 'N × K'],
  };
  assert.deepEqual(Object.keys(formats), ['bf16', 'mxfp8', 'nvfp4']);
  for (const [format, { label }] of Object.entries(formats)) {
    const example = matmulExample(format);
    for (const [product, op] of Object.entries(operations)) {
      const html = matmulPanel({ format, product });
      assert.equal(html.match(/data-matmul=/g).length, 3);
      assert.ok(html.includes(`data-matmul="${format}" aria-pressed="true"`));
      assert.ok(html.includes(`data-product="${product}" aria-pressed="true"`));
      assert.ok(html.includes(op.formula));
      assert.equal(html.match(/class="type"[^>]*>BF16</g).length, 3);
      assert.deepEqual([...html.matchAll(/class="dim"[^>]*>([^<]+)/g)].map(m => m[1]), shapes[product]);
      assert.ok(html.includes(`Sum over ${op.axis}`));
      assert.doesNotMatch(html, /undefined|NaN|\bnull\b/);
      const code = inlineCode('matmul', example, label, product);
      assert.equal(code.match(/<mark>/g).length, 1);
      assert.ok(code.includes(`<mark>${op.out.toLowerCase()} = `));
      assert.ok(code.includes(encodeURIComponent(example.script)));
      assert.ok(code.includes(`download="matmul-${format}.py"`));
    }
  }
});

test('each script uses BF16 boundaries and native PyTorch matrix multiplication', () => {
  for (const format of Object.keys(formats)) {
    const { script, body, helpers, checks } = matmulExample(format);
    assert.ok(script.includes([helpers, body, checks].join('\n\n')));
    assert.match(body, /dtype=torch\.bfloat16/);
    assert.match(checks, /for t in \(x, w, dy, y, dx, dw\):\n    assert t\.dtype == torch\.bfloat16/);
    const mm = format === 'bf16' ? 'torch.mm' : 'mm';
    assert.ok(body.includes(`y = ${mm}(x, w.T)\ndx = ${mm}(dy, w)\ndw = ${mm}(dy.T, x)`));
    if (format === 'bf16') {
      assert.doesNotMatch(script, /quant\(|scaled_mm/);
      continue;
    }
    assert.match(body, /quant\(a\)[\s\S]*quant\(b\.T\)[\s\S]*F\.scaled_mm\([\s\S]*aq, bq\.T/);
    assert.match(body, /output_dtype=torch\.bfloat16/);
    assert.match(body, /SWIZZLE_32_4_4/);
    const html = matmulPanel({ format, product: 'wgrad' });
    if (format === 'mxfp8') {
      assert.match(body, /BlockWise1x32/);
      assert.match(helpers, /float8_e8m0fnu/);
      assert.match(html, /E8M0 scale per 32 E4M3 values/);
    } else {
      assert.match(body, /BlockWise1x16,[\s\S]*TensorWise/);
      assert.match(body, /NO_SWIZZLE/);
      assert.match(helpers, /float4_e2m1fn_x2/);
      assert.match(helpers, /float8_e4m3fn/);
      assert.match(html, /E4M3 scale per 16 E2M1 values · FP32 global scale per tensor/);
      assert.match(helpers, /return q, \[blocks, global_scale\]/);
    }
  }
});

test('all nine matrix diagrams share the same frame and show the matching reduction and call', () => {
  const sizes = { K: 512, N: 384, M: 256 };
  let reference;
  for (const [format, { block }] of Object.entries(formats)) {
    const { body } = matmulExample(format);
    assert.match(body, /M, N, K = 256, 384, 512/);
    for (const [product, { axis, out }] of Object.entries(operations)) {
      const html = matmulPanel({ format, product });
      const [, dimensions] = html.match(/<div class="matmul-dimensions">(.+?)<\/div>/);
      assert.equal(dimensions.replace(/<[^>]+>/g, ''), 'M = 256 · N = 384 · K = 512');
      assert.equal(dimensions.match(/aria-current="true"/g).length, 1);
      assert.ok(dimensions.includes(`aria-current="true">${axis} = ${sizes[axis]}</span>`));
      const [svg] = html.match(/<svg class="compute-flow matmul-map"[\s\S]*?<\/svg>/);
      const positions = svg.matchAll(/<g class="(matrix-node \w+|cuda output-cast)" transform="([^"]+)"/g);
      const frame = {
        viewBox: svg.match(/viewBox="([^"]+)"/)[1],
        blocks: Object.fromEntries(Array.from(positions, ([, name, transform]) => [name, transform])),
        mma: svg.match(/<g class="mma">\s*(<rect[^>]+>)/)[1],
      };
      assert.equal(Object.keys(frame.blocks).length, 4);
      reference ??= frame;
      assert.deepEqual(frame, reference, `${format} ${product} changed the layout`);
      assert.ok(svg.includes(`>Sum over ${axis} = ${sizes[axis]}</text>`));
      if (block) {
        assert.ok(svg.includes(`>Quantize along ${axis}</text>`));
        assert.ok(svg.includes(`>${axis} / ${block} = ${sizes[axis] / block} groups</text>`));
      } else {
        assert.doesNotMatch(svg, /groups|block scales/);
      }
      const call = body.split('\n').find(line => line.startsWith(out.toLowerCase() + ' = '));
      assert.ok(html.includes(`<code>${call}</code>`));
    }
  }
});

test('the CUDA quantization box shows the script scales in fixed rows for every product', () => {
  const { helpers: mx } = matmulExample('mxfp8');
  const { helpers: nv } = matmulExample('nvfp4');
  assert.ok(mx.includes('tiles.abs().amax(2).clamp_min(1e-12)'));
  assert.ok(mx.includes('(peak / 448).log2().ceil().exp2()'));
  assert.ok(nv.includes('peak.amax().clamp_min(1e-12) / (448 * 6)'));
  assert.ok(nv.includes('(peak / (6 * global_scale)).clamp(2**-9, 448)'));
  assert.ok(nv.includes('block_scale.float() * global_scale'));

  let reference;
  for (const product of Object.keys(operations)) {
    assert.doesNotMatch(matmulPanel({ format: 'bf16', product }), /scale-equation|cuda quantization/);
    for (const format of ['mxfp8', 'nvfp4']) {
      const html = matmulPanel({ format, product });
      const [, box] = html.match(/<g class="cuda quantization">([\s\S]*?)<\/g>/);
      const lines = [...box.matchAll(/<text class="scale-equation" ([^>]+)>(.*?)<\/text>/g)];
      const layout = [box.match(/<rect[^>]+>/)[0], ...lines.map(m => m[1])];
      reference ??= layout;
      assert.deepEqual(layout, reference);
      const formulas = lines.map(m => m[2]);
      assert.equal(formulas.length, 4);
      assert.equal(formulas[0], 'aᵢ = max |Tᵢ|');
      if (format === 'mxfp8') {
        assert.equal(formulas[1], 'eᵢ = ⌈log₂(max(aᵢ, 10⁻¹²) / 448)⌉');
        assert.match(formulas[2], /sᵢ = 2<tspan baseline-shift="super"[^>]*>eᵢ<\/tspan>/);
        assert.equal(formulas[3], 'qᵢ = E4M3(Tᵢ / sᵢ)');
      } else {
        assert.equal(formulas[1], 'g = max(max |T|, 10⁻¹²) / (448 × 6)');
        assert.equal(formulas[2], 'sᵢ = E4M3(clamp(aᵢ/(6g), 2⁻⁹, 448))');
        assert.equal(formulas[3], 'qᵢ = E2M1(Tᵢ / (g · sᵢ))');
      }
    }
  }
});

test('NVFP4 labels both FP32 global scales and uses the same pair in the epilogue', () => {
  for (const [product, { a, b }] of Object.entries(operations)) {
    const html = matmulPanel({ format: 'nvfp4', product });
    assert.match(html, /E4M3 block scales/);
    const labels = [...html.matchAll(/<g class="global-scale"[^>]*>([\s\S]*?)<\/g>/g)];
    assert.deepEqual(labels.map(m => m[1].replace(/<[^>]+>/g, '').trim()),
      [`g${a} · FP32 global scale`, `g${b} · FP32 global scale`]);
    assert.ok(html.replace(/<[^>]+>/g, '').includes(`acc × g${a} × g${b} → BF16`));
    for (const format of ['bf16', 'mxfp8']) {
      assert.doesNotMatch(matmulPanel({ format, product }), /global scale/);
    }
  }
});
