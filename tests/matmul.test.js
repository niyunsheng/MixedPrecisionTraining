import assert from 'node:assert/strict';
import test from 'node:test';
import { formats, matmulExample, matmulKernel, operations, readMatmul } from '../src/matmul.js';
import { matmulDiagram, matmulPanel } from '../src/matmul-view.js';
import { inlineCode } from '../src/pytorch-view.js';

const examples = Object.keys(formats).flatMap(format =>
  (format === 'bf16' ? ['real'] : ['real', 'fake']).map(qat => ({ format, qat })));

test('matrix selection accepts only supported products, formats and QAT modes', () => {
  const params = new URLSearchParams();
  const baseline = { format: 'bf16', product: 'fwd', qat: 'real' };
  assert.deepEqual(readMatmul(params), baseline);
  for (const { format, qat } of examples) for (const product of Object.keys(operations)) {
    params.set('matmul', format);
    params.set('product', product);
    params.set('qat', qat);
    assert.deepEqual(readMatmul(params), { format, product, qat });
  }
  for (const bad of ['unknown', 'constructor', '__proto__', 'fp32']) {
    params.set('matmul', bad);
    params.set('product', bad);
    assert.deepEqual(readMatmul(params), baseline);
  }
});

test('every diagram traces the correct BF16 product and highlights the corresponding PyTorch call', () => {
  const shapes = {
    fwd: ['M × K', 'K × N', 'M × N'],
    dgrad: ['M × N', 'N × K', 'M × K'],
    wgrad: ['N × M', 'M × K', 'N × K'],
  };
  assert.deepEqual(Object.keys(formats), ['bf16', 'mxfp8', 'nvfp4', 'w4a8']);
  const filenames = new Set();
  for (const { format, qat } of examples) {
    const example = matmulExample(format, qat);
    filenames.add(example.filename);
    for (const [product, op] of Object.entries(operations)) {
      const html = matmulPanel({ format, product, qat });
      assert.equal(html.match(/data-matmul=/g).length, 4);
      assert.ok(html.includes(`data-matmul="${format}" aria-pressed="true"`));
      assert.ok(html.includes(`data-product="${product}" aria-pressed="true"`));
      assert.equal(/class="filters qat-options"[^>]* hidden/.test(html), format === 'bf16');
      assert.ok(html.includes(`data-qat="${qat}" aria-pressed="true"`));
      const formula = { fwd: 'Y = X̂Ŵᵀ', dgrad: 'dX = dY Ŵ', wgrad: 'dW = dYᵀ X̂' };
      assert.ok(html.includes(qat === 'fake' ? formula[product] : op.formula));
      assert.equal(html.match(/class="type"[^>]*>BF16</g).length, 3);
      assert.deepEqual([...html.matchAll(/class="dim"[^>]*>([^<]+)/g)].map(m => m[1]), shapes[product]);
      assert.ok(html.includes(`Sum over ${op.axis}`));
      assert.doesNotMatch(html, /undefined|NaN|\bnull\b/);
      const code = inlineCode('matmul', example, matmulKernel({ format, product, qat }), product);
      assert.equal(code.match(/<mark>/g).length, 1);
      assert.ok(code.includes(`<mark>${op.out.toLowerCase()} = `));
      assert.ok(code.includes(encodeURIComponent(example.script)));
      assert.ok(code.includes(`download="${example.filename}"`));
    }
  }
  assert.equal(filenames.size, 7);
});

test('BF16 and real quant scripts preserve BF16 boundaries and use native matrix multiplication', () => {
  for (const format of Object.keys(formats)) {
    const { script, body, helpers, checks } = matmulExample(format);
    assert.ok(script.includes([helpers, body, checks].join('\n\n')));
    assert.match(body, /dtype=torch\.bfloat16/);
    assert.match(checks, /for t in \(x, w, dy, y, dx, dw\):\n    assert t\.dtype == torch\.bfloat16/);
    if (format === 'w4a8') {
      assert.ok(body.includes('y = mm(x, w.T)\ndx = mm(dy, w)\ndw = mm(dy.T, x, w4=False)'));
      continue;
    }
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
    if (format !== 'nvfp4') {
      assert.match(body, /BlockWise1x32/);
      assert.match(helpers, /float8_e8m0fnu/);
      assert.match(html, /E8M0 scale per 32 E4M3 values/);
    } else {
      assert.match(body, /BlockWise1x16,[\s\S]*TensorWise/);
      assert.match(body, /NO_SWIZZLE/);
      assert.match(helpers, /float4_e2m1fn_x2/);
      assert.match(helpers, /float8_e4m3fn/);
      assert.match(html, /E4M3 scale per 16 E2M1 values · FP32 global scale per tensor/);
      assert.ok(helpers.includes('return q.flatten(1), [blocks, global_scale]'));
    }
  }
});

test('all 21 matrix diagrams share the same frame and show the matching reduction and call', () => {
  const sizes = { K: 512, N: 384, M: 256 };
  let reference;
  for (const { format, qat } of examples) {
    const { block } = formats[format];
    const { body } = matmulExample(format, qat);
    assert.match(body, /M, N, K = 256, 384, 512/);
    for (const [product, { axis, out }] of Object.entries(operations)) {
      const html = matmulPanel({ format, product, qat });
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
      if (block && (qat === 'real' || product === 'fwd')) {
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

test('both MX quantizers use RCEIL in the script and the forward diagram for each QAT mode', () => {
  for (const [format, limit] of [['mxfp8', '448'], ['w4a8', '(6 if fp4 else 448)']]) {
    for (const qat of ['real', 'fake']) {
      const { script } = matmulExample(format, qat);
      assert.ok(script.includes('tiles = t.float().contiguous().view(rows, k // 32, 32)'));
      assert.ok(script.includes('peak = tiles.abs().amax(-1)'));
      assert.ok(script.includes(`scale = (peak.clamp_min(1e-12) / ${limit}).log2().ceil().exp2()`));
      const svg = matmulDiagram({ format, qat, product: 'fwd' });
      assert.match(svg, /· RCEIL<\/text>/);
      assert.ok(svg.includes(`⌈log₂(max(aᵢ, 10⁻¹²) / ${format === 'w4a8' ? 'R' : '448'})⌉`));
    }
  }
});

test('the CUDA quantization box shows the script scales in fixed rows for every product', () => {
  const { helpers: nv } = matmulExample('nvfp4');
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
    for (const format of ['bf16', 'mxfp8', 'w4a8']) {
      assert.doesNotMatch(matmulPanel({ format, product }), /global scale/);
    }
  }
});

test('real W4A8 calls QuACK for all products and quantizes only W as MXFP4', () => {
  const { helpers, script } = matmulExample('w4a8');
  assert.ok(script.startsWith("# pip install 'quack-kernels[cu13]==0.6.5'"));
  assert.deepEqual(script.match(/^from quack\..+$/gm), [
    'from quack.blockscaled import pack_scale_2d_to_blocked_contig as pack_scales',
    'from quack.gemm import gemm',
  ]);
  assert.ok(helpers.includes('pack_e2m1(values) if fp4 else values.to(torch.float8_e4m3fn)'));
  assert.ok(helpers.includes('pack_scales(scale.to(torch.float8_e8m0fnu))'));
  assert.ok(helpers.includes('def mm(a, b, *, w4=True)'));
  assert.ok(helpers.includes('aq, sa = quant(a)\n    bq, sb = quant(b.T, fp4=w4)'));
  assert.ok(helpers.includes('gemm(aq, bq, out,'));
  assert.ok(helpers.includes('SFA=sa, SFB=sb, bs_format_a="mxfp8_e4m3"'));
  assert.ok(helpers.includes('bs_format_b="mxfp4" if w4 else "mxfp8_e4m3"'));
  assert.doesNotMatch(script, /torch\.mm|scaled_mm|triton|_compile_kernel|mma\.sync|to_mx|dequant|fake_quant/);
  for (const [product, { a, b }] of Object.entries(operations)) {
    const svg = matmulDiagram({ format: 'w4a8', product });
    assert.equal(matmulKernel({ format: 'w4a8', product }), 'QuACK GEMM');
    const wires = [...svg.matchAll(/<text class="wire-type"[^>]*>([^<]+)/g)].map(m => m[1]);
    assert.deepEqual(wires, ['E4M3', b === 'W' ? 'E2M1' : 'E4M3', 'FP32']);
    assert.match(svg, /E8M0 block scales/);
    assert.match(svg, /Block-scaled MMA/);
    if (b === 'W') {
      assert.ok(svg.includes(`${a} · MXFP8`));
      assert.match(svg, /W · MXFP4/);
      assert.match(svg, /R = 448,  qᵢ = E4M3/);
      assert.match(svg, /R = 6,  qᵢ = E2M1/);
    } else {
      assert.match(svg, /dY and X · MXFP8/);
      assert.doesNotMatch(svg, /E2M1/);
    }
  }
});

test('fake quantization dequantizes before the BF16 product and reuses forward values through the STE', () => {
  assert.deepEqual(matmulExample('bf16', 'fake'), matmulExample('bf16'));
  for (const format of ['mxfp8', 'nvfp4', 'w4a8']) {
    const { helpers, script, body, checks } = matmulExample(format, 'fake');
    assert.doesNotMatch(script, /quack|scaled_mm|pack_e2m1|BlockWise|Swizzle|Blackwell/i);
    assert.ok(helpers.includes('dq = (q * scale.unsqueeze(-1)).reshape_as(t).bfloat16()'));
    assert.ok(helpers.includes('return dq.detach() + (t - t.detach())'));
    assert.equal(body.match(/fake_quant\(/g).length, 2);
    assert.equal(body.includes('fp4=True'), format === 'w4a8');
    assert.ok(body.includes('y = torch.mm(x_fq, w_fq.T)\ndx = torch.mm(dy, w_fq)\ndw = torch.mm(dy.T, x_fq)'));
    assert.match(checks, /y\.backward\(dy\)[\s\S]*assert_close\(x.grad, dx\)[\s\S]*assert_close\(w.grad, dw\)/);
    for (const [product, { b, out }] of Object.entries(operations)) {
      const svg = matmulDiagram({ format, product, qat: 'fake' });
      assert.match(svg, /BF16 × BF16/);
      assert.doesNotMatch(svg, /Block-scaled MMA|class="global-scale"|class="scale-path"/);
      if (product === 'fwd') {
        const real = matmulDiagram({ format, product });
        const rows = /<text class="scale-equation".+?<\/text>/g;
        assert.deepEqual(svg.match(rows), real.match(rows));
        assert.ok(svg.includes('Dequantize · qᵢ × sᵢ' + (format === 'nvfp4' ? ' × g' : '') + '</text>'));
      } else {
        assert.doesNotMatch(svg, /Quantize along|cuda quantization/);
        assert.match(svg, /dY stays in BF16/);
        assert.ok(svg.includes(`Reuse ${b}̂ from FWD`));
        assert.ok(svg.includes(`STE · ∂${out[1]}̂/∂${out[1]} ≈ 1`));
        if (format === 'w4a8') assert.ok(svg.includes((b === 'W' ? 'MXFP4' : 'MXFP8') + ' → BF16'));
      }
    }
  }
});
