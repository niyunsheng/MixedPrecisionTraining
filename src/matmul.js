export const operations = {
  fwd:   { step: 1, a: 'X',  b: 'W', out: 'Y',  axis: 'K', formula: 'Y = XWᵀ',   fakeFormula: 'Y = X̂Ŵᵀ' },
  dgrad: { step: 2, a: 'dY', b: 'W', out: 'dX', axis: 'N', formula: 'dX = dY W', fakeFormula: 'dX = dY Ŵ' },
  wgrad: { step: 2, a: 'dY', b: 'X', out: 'dW', axis: 'M', formula: 'dW = dYᵀ X', fakeFormula: 'dW = dYᵀ X̂' },
};

export const formats = {
  bf16: { label: 'BF16', dtype: 'BF16', device: 'Ampere or newer' },
  mxfp8: { label: 'MXFP8', dtype: 'E4M3', scale: 'E8M0', block: 32, device: 'Blackwell' },
  nvfp4: { label: 'NVFP4', dtype: 'E2M1', scale: 'E4M3', block: 16, device: 'Blackwell' },
  w4a8: { label: 'W MXFP4 × A MXFP8', dtype: 'E4M3', weightDtype: 'E2M1', scale: 'E8M0', block: 32, device: 'Blackwell' },
};

export const qatModes = { real: 'Real Quant QAT', fake: 'Fake Quant QAT' };

// Keep the operand sizes and transposes identical in the diagram and script.
export const dimensions = { M: 256, N: 384, K: 512 };

export function operands(product) {
  const { a, b } = operations[product];
  return [
    { name: a, transpose: product === 'wgrad' },
    { name: b, transpose: product === 'fwd' },
  ];
}

export function isFake(format, qat) {
  return format !== 'bf16' && qat === 'fake';
}

export function matmulKernel({ format, qat }) {
  if (format === 'bf16') return 'torch.mm';
  if (isFake(format, qat)) return 'torch.mm · STE';
  if (format === 'w4a8') return 'QuACK GEMM';
  return 'F.scaled_mm';
}

export function productCall(format, product, qat) {
  const fake = isFake(format, qat);
  const mm = format === 'bf16' || fake ? 'torch.mm' : 'mm';
  const inputs = operands(product).map(({ name, transpose }) => {
    const suffix = fake && name !== 'dY' ? '_fq' : '';
    return name.toLowerCase() + suffix + (transpose ? '.T' : '');
  });
  if (format === 'w4a8' && !fake && product === 'wgrad') inputs.push('w4=False');
  return `${operations[product].out.toLowerCase()} = ${mm}(${inputs.join(', ')})`;
}

export function readMatmul(params) {
  const requested = params.get('matmul');
  const format = Object.hasOwn(formats, requested) ? requested : 'bf16';
  const product = params.get('product');
  return {
    format,
    product: Object.hasOwn(operations, product) ? product : 'fwd',
    qat: isFake(format, params.get('qat')) ? 'fake' : 'real',
  };
}

// Both QAT modes select the same E2M1 code. Only real GEMM needs packed nibbles.
const e2m1Codes = `# Codes 0..7 represent 0, 0.5, 1, 1.5, 2, 3, 4, 6. Ties go to even codes.
    u = t.abs()
    lo = t.new_tensor([0.25, 1.25, 2.5, 5.0])
    hi = t.new_tensor([0.75, 1.75, 3.5])
    code = torch.bucketize(u, lo) + torch.bucketize(u, hi, right=True)`;

const packE2M1 = `def pack_e2m1(t):
    ${e2m1Codes}
    bits = code.byte() | ((t < 0).byte() << 3)
    packed = bits[..., ::2] | (bits[..., 1::2] << 4)
    return packed.view(torch.float4_e2m1fn_x2)`;

const roundE2M1 = `def round_e2m1(t):
    ${e2m1Codes}
    levels = t.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    return t.sign() * levels[code]`;

function blockScales(format) {
  const { block } = formats[format];
  const scales = format === 'nvfp4' ? `# One FP32 global scale for this input tensor.
    global_scale = peak.amax().clamp_min(1e-12) / (448 * 6)
    # One E4M3 block scale per 16 values.
    block_scale = (peak / (6 * global_scale)).clamp(2**-9, 448)
    block_scale = block_scale.to(torch.float8_e4m3fn)
    scale = block_scale.float() * global_scale` : `# RCEIL rounds the required scale up to a power of two.
    scale = (peak.clamp_min(1e-12) / ${format === 'w4a8' ? '(6 if fp4 else 448)' : '448'}).log2().ceil().exp2()`;
  return `rows, k = t.shape
    tiles = t.float().contiguous().view(rows, k // ${block}, ${block})
    peak = tiles.abs().amax(-1)
    ${scales}`;
}

// QuACK packs its own scale tensor. F.scaled_mm expects a flat, swizzled array.
function packedOutput(format) {
  if (format === 'w4a8') return 'return q.flatten(1), pack_scales(scale.to(torch.float8_e8m0fnu))';
  const nv = format === 'nvfp4';
  return `# SWIZZLE_32_4_4 packs each 128 x 4 scale tile in hardware order.
    table = ${nv ? 'block_scale' : 'scale'}.view(rows // 128, 4, 32, k // ${4 * formats[format].block}, 4)
    blocks = table.permute(0, 3, 2, 1, 4).flatten()
    return q.flatten(1), ${nv ? '[blocks, global_scale]' : 'blocks.to(torch.float8_e8m0fnu)'}`;
}

const fakeOutput = `dq = (q * scale.unsqueeze(-1)).reshape_as(t).bfloat16()
    # Straight-through estimator (STE). Forward value = dq, gradient = 1.
    return dq.detach() + (t - t.detach())`;

function quantizer(format, fake) {
  const mixed = format === 'w4a8';
  const fp4 = fake ? 'round_e2m1(values)' : 'pack_e2m1(values)';
  const fp8 = 'values.to(torch.float8_e4m3fn)' + (fake ? '.float()' : '');
  const convert = mixed ? `${fp4} if fp4 else ${fp8}` : format === 'nvfp4' ? fp4 : fp8;
  const helper = format === 'mxfp8' ? '' : (fake ? roundE2M1 : packE2M1) + '\n\n';
  return `${helper}def ${fake ? 'fake_quant' : 'quant'}(t${mixed ? ', fp4=False' : ''}):
    ${blockScales(format)}
    values = tiles / scale.unsqueeze(-1)
    q = ${convert}
    ${fake ? fakeOutput : packedOutput(format)}`;
}

const quackMatmul = `def mm(a, b, *, w4=True):
    # QuACK expects A and B.T in row-major layout, grouped along the reduction axis.
    aq, sa = quant(a)
    bq, sb = quant(b.T, fp4=w4)
    out = a.new_empty((a.size(0), b.size(1)))
    gemm(aq, bq, out, C=None, tile_count_semaphore=None,
         tile_M=128, tile_N=128, cluster_M=1, cluster_N=1,
         SFA=sa, SFB=sb, bs_format_a="mxfp8_e4m3",
         bs_format_b="mxfp4" if w4 else "mxfp8_e4m3")
    return out`;

const scaleModes = {
  mxfp8: `mode = F.ScalingType.BlockWise1x32
order = F.SwizzleType.SWIZZLE_32_4_4`,
  nvfp4: `mode = [F.ScalingType.BlockWise1x16,
        F.ScalingType.TensorWise]
order = [F.SwizzleType.SWIZZLE_32_4_4,
         F.SwizzleType.NO_SWIZZLE]`,
};

function scaledMatmul(format) {
  return `${scaleModes[format]}

def mm(a, b):
    # Group both operands along the reduction axis.
    aq, sa = quant(a)
    bq, sb = quant(b.T)
    return F.scaled_mm(
        aq, bq.T, sa, mode, sb, mode,
        swizzle_a=order, swizzle_b=order,
        output_dtype=torch.bfloat16,
    )`;
}

function scriptHelpers(format, fake) {
  if (fake) return `import torch\n\n${quantizer(format, true)}`;
  if (format === 'w4a8') return `import torch
from quack.blockscaled import pack_scale_2d_to_blocked_contig as pack_scales
from quack.gemm import gemm

${quantizer(format, false)}

${quackMatmul}`;

  const { label, device } = formats[format];
  const scaled = format !== 'bf16';
  return `import torch${scaled ? '\nimport torch.nn.functional as F' : ''}

if not torch.cuda.is_available() or not torch.version.cuda:
    raise RuntimeError("Use a CUDA build of PyTorch")
if torch.cuda.get_device_capability() < (${scaled ? '10' : '8'}, 0):
    raise RuntimeError("${label} requires NVIDIA ${device}")${scaled ? `
if not hasattr(F, "scaled_mm"):
    raise RuntimeError("Requires PyTorch with F.scaled_mm")

${quantizer(format, false)}` : ''}`;
}

export function matmulExample(format, qat = 'real') {
  const { label } = formats[format];
  const fake = isFake(format, qat);
  const quack = format === 'w4a8' && !fake;
  const helpers = scriptHelpers(format, fake);
  const inputs = `torch.manual_seed(0)
M, N, K = ${dimensions.M}, ${dimensions.N}, ${dimensions.K}
opts = dict(device=${fake ? '"cuda" if torch.cuda.is_available() else "cpu"' : '"cuda"'}, dtype=torch.bfloat16)
x = torch.randn(M, K, **opts)
w = torch.randn(N, K, **opts)
dy = torch.randn(M, N, **opts)`;
  const prepare = fake ? `# Quantize along K once. Backward reuses both BF16 tensors.
x_fq = fake_quant(x.requires_grad_())
w_fq = fake_quant(w.requires_grad_()${format === 'w4a8' ? ', fp4=True' : ''})`
    : scaleModes[format] ? scaledMatmul(format) : '';
  const products = Object.keys(operations).map(product => productCall(format, product, qat));
  const body = [inputs, prepare, products.join('\n')].filter(Boolean).join('\n\n');
  const checks = `${fake ? `# Check the explicit BF16 backward products against autograd through the STE.
y.backward(dy)
torch.testing.assert_close(x.grad, dx)
torch.testing.assert_close(w.grad, dw)
` : ''}assert y.shape == (M, N)
assert dx.shape == x.shape and dw.shape == w.shape
for t in (x, w, dy, y, dx, dw):
    assert t.dtype == torch.bfloat16
print("Y, dX, dW", y.shape, dx.shape, dw.shape, y.dtype)`;
  const title = format === 'bf16' ? label : `${label} · ${qatModes[qat]}`;
  const header = quack ? "pip install 'quack-kernels[cu13]==0.6.5'" : `${title} linear layer with BF16 inputs and outputs`;
  const script = `# ${header}\n${helpers}\n\n${body}\n\n${checks}\n`;
  const notes = [];
  if (fake) notes.push('Forward rounds X and W to the selected formats and dequantizes to BF16. Backward reuses these values with BF16 dY and a straight-through estimator.');
  else if (quack) notes.push('PyTorch quantizes with RCEIL. QuACK packs the scales and runs GEMM. Y and dX use MXFP8 × MXFP4. Both dW inputs use MXFP8.');
  else if (format !== 'bf16') notes.push('Each call quantizes both BF16 inputs before F.scaled_mm. The quantized tensors and scales are temporary.');
  if (format === 'nvfp4') notes.push('This example uses 1D scaling and deterministic rounding.');
  return { filename: `matmul-${format}${fake ? '-fake' : ''}.py`, helpers, body, checks, script, notes };
}
