export const operations = {
  fwd:   { step: 1, a: 'X',  b: 'W', out: 'Y',  axis: 'K', formula: 'Y = XWᵀ' },
  dgrad: { step: 2, a: 'dY', b: 'W', out: 'dX', axis: 'N', formula: 'dX = dY W' },
  wgrad: { step: 2, a: 'dY', b: 'X', out: 'dW', axis: 'M', formula: 'dW = dYᵀ X' },
};

export const formats = {
  bf16: { label: 'BF16', dtype: 'BF16', device: 'Ampere or newer' },
  mxfp8: { label: 'MXFP8', dtype: 'E4M3', scale: 'E8M0', block: 32, device: 'Blackwell' },
  nvfp4: { label: 'NVFP4', dtype: 'E2M1', scale: 'E4M3', block: 16, device: 'Blackwell' },
};

// Keep the operand sizes and transposes identical in the diagram and script.
export const dimensions = { M: 256, N: 384, K: 512 };

export function operands(product) {
  const { a, b } = operations[product];
  return [
    { name: a, transpose: product === 'wgrad' },
    { name: b, transpose: product === 'fwd' },
  ];
}

export function productCall(format, product) {
  const mm = format === 'bf16' ? 'torch.mm' : 'mm';
  const inputs = operands(product).map(({ name, transpose }) => name.toLowerCase() + (transpose ? '.T' : ''));
  return `${operations[product].out.toLowerCase()} = ${mm}(${inputs.join(', ')})`;
}

export function readMatmul(params) {
  const format = params.get('matmul');
  const product = params.get('product');
  return {
    format: Object.hasOwn(formats, format) ? format : 'bf16',
    product: Object.hasOwn(operations, product) ? product : 'fwd',
  };
}

const mxQuantizer = `def quant(t):
    rows, k = t.shape
    tiles = t.float().contiguous().view(rows, k // 32, 32)
    peak = tiles.abs().amax(2).clamp_min(1e-12)
    scale = (peak / 448).log2().ceil().exp2()
    q = (tiles / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    # SWIZZLE_32_4_4 packs each 128 x 4 scale tile in hardware order.
    scale = scale.view(rows // 128, 4, 32, k // 128, 4)
    packed = scale.permute(0, 3, 2, 1, 4).flatten().to(torch.float8_e8m0fnu)
    return q.reshape_as(t), packed`;

const nvQuantizer = `def pack_e2m1(t):
    # Positive codes 0..7 represent 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    # Alternate the midpoint comparison to round ties to even.
    u = t.abs().contiguous()
    lo = t.new_tensor([0.25, 1.25, 2.5, 5.0])
    hi = t.new_tensor([0.75, 1.75, 3.5])
    code = torch.bucketize(u, lo)
    code += torch.bucketize(u, hi, right=True)
    bits = code.byte() | ((t < 0).byte() << 3)
    packed = bits[:, 0::2] | (bits[:, 1::2] << 4)
    return packed.contiguous().view(torch.float4_e2m1fn_x2)

def quant(t):
    rows, k = t.shape
    tiles = t.float().contiguous().view(rows, k // 16, 16)
    peak = tiles.abs().amax(-1)
    # One FP32 global scale for this input tensor.
    global_scale = peak.amax().clamp_min(1e-12) / (448 * 6)
    # One E4M3 block scale per 16 values.
    block_scale = (peak / (6 * global_scale)).clamp(2**-9, 448)
    block_scale = block_scale.to(torch.float8_e4m3fn)
    scale = block_scale.float() * global_scale
    values = tiles / scale.unsqueeze(-1)
    q = pack_e2m1(values.reshape_as(t))
    # SWIZZLE_32_4_4 groups the block scales in 128 x 4 tiles.
    table = block_scale.view(rows // 128, 4, 32, k // 64, 4)
    blocks = table.permute(0, 3, 2, 1, 4).flatten()
    return q, [blocks, global_scale]`;

const scaleModes = {
  mxfp8: `mode = F.ScalingType.BlockWise1x32
order = F.SwizzleType.SWIZZLE_32_4_4`,
  nvfp4: `mode = [F.ScalingType.BlockWise1x16,
        F.ScalingType.TensorWise]
order = [F.SwizzleType.SWIZZLE_32_4_4,
         F.SwizzleType.NO_SWIZZLE]`,
};

export function matmulExample(format) {
  const { label, device } = formats[format];
  const scaled = format !== 'bf16';
  const quantizer = format === 'mxfp8' ? mxQuantizer : nvQuantizer;
  const helpers = `import torch${scaled ? '\nimport torch.nn.functional as F' : ''}

if not torch.cuda.is_available() or not torch.version.cuda:
    raise RuntimeError("Use a CUDA build of PyTorch")
if torch.cuda.get_device_capability() < (${scaled ? '10' : '8'}, 0):
    raise RuntimeError("${label} requires NVIDIA ${device}")
${scaled ? `if not hasattr(F, "scaled_mm"):
    raise RuntimeError("Requires PyTorch with F.scaled_mm")

${quantizer}
` : ''}`.trimEnd();
  const inputs = `torch.manual_seed(0)
M, N, K = ${dimensions.M}, ${dimensions.N}, ${dimensions.K}
opts = dict(device="cuda", dtype=torch.bfloat16)
x = torch.randn(M, K, **opts)
w = torch.randn(N, K, **opts)
dy = torch.randn(M, N, **opts)`;
  const products = Object.keys(operations).map(product => productCall(format, product));
  const body = inputs + '\n\n' + (scaled ? `${scaleModes[format]}

def mm(a, b):
    # Group both operands along the reduction axis.
    aq, sa = quant(a)
    bq, sb = quant(b.T)
    return F.scaled_mm(
        aq, bq.T, sa, mode, sb, mode,
        swizzle_a=order, swizzle_b=order,
        output_dtype=torch.bfloat16,
    )

` : '') + products.join('\n');
  const checks = `assert y.shape == (M, N)
assert dx.shape == x.shape and dw.shape == w.shape
for t in (x, w, dy, y, dx, dw):
    assert t.dtype == torch.bfloat16
print("Y, dX, dW", y.shape, dx.shape, dw.shape, y.dtype)`;
  const script = `# ${label} linear layer with BF16 inputs and outputs\n${helpers}\n\n${body}\n\n${checks}\n`;
  const notes = scaled ? ['Each call quantizes both BF16 inputs before F.scaled_mm. The quantized tensors and scales are temporary.'] : [];
  if (format === 'nvfp4') notes.push('This example uses 1D scaling and deterministic rounding.');
  return { filename: `matmul-${format}.py`, helpers, body, checks, script, notes };
}
