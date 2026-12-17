import { dimensions, formats, isFake, operands, operations, productCall, qatModes } from './matmul.js';
import { icon } from './icons.js';

// Each grid axis represents the corresponding script dimension at 1:64.
const extent = Object.fromEntries(Object.entries(dimensions).map(([axis, size]) => [axis, size / 64]));
const axes = { Y: ['M', 'N'], dX: ['M', 'K'], dW: ['N', 'K'] };

function matrix(x, y, name, rows, cols, side) {
  const cells = [];
  for (let i = 0; i < extent[rows]; i++) {
    for (let j = 0; j < extent[cols]; j++) {
      const lit = (side === 'right' || i === 1) && (side === 'left' || j === 3);
      cells.push(`<rect class="${lit ? 'lit-cell' : 'cell'}" x="${j * 7}" y="${i * 7}" width="5.9" height="5.9" rx="1"/>`);
    }
  }
  return `<g class="matrix-node ${side}" transform="translate(${x} ${y})">
    <rect class="box" width="190" height="74" rx="10"/>
    <g transform="translate(${40 - extent[cols] * 3.5} ${37 - extent[rows] * 3.5})">${cells.join('')}</g>
    <text class="matrix-name" x="80" y="32">${name}</text>
    <text class="type" x="177" y="31" text-anchor="end">BF16</text>
    <text class="dim" x="80" y="56">${rows} × ${cols}</text>
  </g>`;
}

function arrow(d, scale = false) {
  const type = scale ? 'scale' : 'data';
  return `<path d="${d}" class="${type}-path" marker-end="url(#matmul-${type})"/>`;
}

function marker(type) {
  return `<marker id="matmul-${type}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5.6" markerHeight="5.6" orient="auto">
    <path class="${type}-head" d="M0 0 10 5 0 10 2 5Z"/></marker>`;
}

const globalSymbol = name =>
  `<tspan class="math">g<tspan baseline-shift="sub" font-size="75%">${name}</tspan></tspan>`;

// The input is T and Tᵢ is a group along the reduction axis. Use the same
// decode scales, rounding order and lower bounds as the runnable quantizers.
function scaleEquations(nv, mixed, a) {
  const exponent = limit => `⌈log₂(max(aᵢ, 10⁻¹²) / ${limit})⌉`;
  const rows = nv ? [
    ['Global FP32', 'g = max(max |T|, 10⁻¹²) / (448 × 6)'],
    ['Block scale', 'sᵢ = E4M3(clamp(aᵢ/(6g), 2⁻⁹, 448))'],
    ['Values', 'qᵢ = E2M1(Tᵢ / (g · sᵢ))'],
  ] : mixed ? [
    ['Block scale', `sᵢ = 2<tspan baseline-shift="super" font-size="80%">${exponent('R')}</tspan>`],
    [`${a} · MXFP8`, 'R = 448,  qᵢ = E4M3(Tᵢ / sᵢ)'],
    ['W · MXFP4', 'R = 6,  qᵢ = E2M1(Tᵢ / sᵢ)'],
  ] : [
    ['Exponent', `eᵢ = ${exponent(448)}`],
    ['Block scale', 'sᵢ = 2<tspan baseline-shift="super" font-size="75%">eᵢ</tspan>'],
    ['Values', 'qᵢ = E4M3(Tᵢ / sᵢ)'],
  ];
  rows.unshift(['Block peak', 'aᵢ = max |Tᵢ|']);
  return rows.map(([label, expression], i) => {
    const y = 177 + 24 * i;
    return `<text class="scale-label" x="57" y="${y}">${label}</text>
      <text class="scale-equation" x="151" y="${y}">${expression}</text>`;
  }).join('');
}

// Each input has one global scale. Only the block scales enter the MMA.
function globalScale(name, x, path) {
  return `${arrow(path, true)}
    <g class="global-scale" transform="translate(${x} 376)">
      <rect width="178" height="30" rx="8"/>
      <text x="89" y="20" text-anchor="middle">${globalSymbol(name)} · FP32 global scale</text>
    </g>
    ${arrow(`M${x+89} 407V423`, true)}`;
}

export function matmulFormula({ format, product, qat }) {
  const { formula, fakeFormula } = operations[product];
  return isFake(format, qat) ? fakeFormula : formula;
}

function quantization(format, product, fake) {
  const { dtype, weightDtype, scale, block } = formats[format];
  const { a, b, axis } = operations[product];
  const nv = format === 'nvfp4';
  const mixed = format === 'w4a8' && b === 'W';
  const groups = `${axis} / ${block} = ${dimensions[axis] / block} groups`;
  const quant = mixed ? `${a} uses E4M3 and W uses E2M1, each with an E8M0 scale per 32 values` :
    `${scale} scale per ${block} ${dtype} values${nv ? ' · FP32 global scale per tensor' : ''}`;
  const rule = nv
    ? 'Divide the tensor peak floored at 1e-12 by the product of 448 and 6. Divide each block peak by 6 times that global scale, clamp to [2⁻⁹, 448] and round to E4M3.'
    : `RCEIL divides each block peak floored at 1e-12 by ${mixed ? '448 for E4M3 or 6 for E2M1' : '448'} and rounds up to a power of two.`;
  const desc = `Quantize along ${axis}. ${groups}. ${quant}. ${rule}${fake ? ' Dequantize both operands to BF16 before multiplication.' : ''}`;
  const note = format === 'w4a8' && !mixed ? 'dY and X · MXFP8' : `${scale} per ${block} values`;
  const wires = fake ? `<text class="dequant" x="230" y="290">Dequantize · qᵢ × sᵢ${nv ? ' × g' : ''}</text>` :
    arrow('M153 266V303', true) + arrow('M307 266V303', true) +
    `<text class="scale-type" x="230" y="290">${scale} block scales</text>`;
  const svg = `<g class="cuda quantization">
      <rect x="42" y="104" width="376" height="161" rx="10"/>
      <text class="core-name" x="57" y="126">CUDA Cores</text>
      <text class="core-note" x="57" y="146">${note}${nv ? '' : ' · RCEIL'}</text>
      <text class="core-action" x="401" y="126" text-anchor="end">Quantize along ${axis}</text>
      <text class="core-note" x="401" y="146" text-anchor="end">${groups}</text>
      <path class="scale-rule" d="M57 155H403"/>
      ${scaleEquations(nv, mixed, a)}
    </g>
    ${arrow('M86 266V303')}${arrow('M374 266V303')}
    <g text-anchor="middle">
      <text class="wire-type" x="118" y="290">${fake ? 'BF16' : dtype}</text>
      ${wires}
      <text class="wire-type" x="342" y="290">${fake ? 'BF16' : mixed ? weightDtype : dtype}</text>
    </g>`;
  return { svg, desc };
}

function directInputs(format, product) {
  if (format === 'bf16') return {
    svg: '<text class="core-note" x="230" y="197" text-anchor="middle">Direct BF16 inputs</text>',
    desc: 'Direct BF16 inputs.',
  };
  // The gradient of the quantizer is approximated by the identity. Only
  // the opposite operand's saved, dequantized value enters this product.
  const { b, out } = operations[product];
  const saved = format === 'w4a8' ? (b === 'W' ? 'MXFP4' : 'MXFP8') : formats[format].label;
  const t = out.slice(1);
  return {
    svg: `<g class="ste" text-anchor="middle">
      <text class="core-action" x="230" y="151">Reuse ${b}̂ from FWD</text>
      <text class="core-note" x="230" y="175">${saved} → BF16</text>
      <text class="core-note" x="230" y="199">dY stays in BF16</text>
      <text class="core-action" x="230" y="238">STE · ∂${t}̂/∂${t} ≈ 1</text>
    </g>`,
    desc: `Reuse ${b} dequantized from ${saved} in forward. dY stays in BF16. Pass ${out} through the quantizer with a straight-through estimator.`,
  };
}

export function matmulDiagram({ format, product, qat = 'real' }) {
  const { a, b, out, axis } = operations[product];
  const [rows, cols] = axes[out];
  const fake = isFake(format, qat);
  const scaled = format !== 'bf16' && !fake;
  const quantize = scaled || (fake && product === 'fwd');
  const { svg, desc } = quantize ? quantization(format, product, fake) : directInputs(format, product);
  const [left, right] = operands(product).map(({ name, transpose }) =>
    name + (fake && !quantize && name === b ? '̂' : '') + (transpose ? 'ᵀ' : ''));
  const nv = scaled && format === 'nvfp4';
  const length = dimensions[axis];
  const cast = nv ? `acc × ${globalSymbol(a)} × ${globalSymbol(b)} → BF16` : 'Round FP32 to BF16';
  const rescale = nv ? `Multiply by the FP32 global scales of ${a} and ${b}, then round to BF16.` : cast + '.';
  const dot = scaled ? 'Block-scaled MMA' : 'BF16 × BF16';
  const formula = matmulFormula({ format, product, qat });
  const mode = format === 'bf16' ? 'BF16' : `${formats[format].label} · ${qatModes[qat]}`;
  // Direct paths bypass the quantizer without moving the matrices or MMA.
  return `<svg class="compute-flow matmul-map" viewBox="0 0 460 564" role="img" aria-label="${mode}. ${formula}. Both inputs are BF16. ${desc}
    ${dot} with an FP32 accumulator. Sum over ${axis} = ${length}. ${rescale} Output ${out} is BF16.">
    <defs>${marker('data')}${marker('scale')}</defs>
    ${matrix(22, 7, left, rows, axis, 'left')}
    <text x="230" y="51" text-anchor="middle" class="multiply-sign">×</text>
    ${matrix(248, 7, right, axis, cols, 'right')}
    ${arrow(`M117 82V${quantize ? 102 : 303}`)}
    ${arrow(`M343 82V${quantize ? 102 : 303}`)}
    ${svg}
    <g class="mma">
      <rect x="42" y="305" width="376" height="58" rx="10"/>
      <text class="core-name" x="57" y="330">Tensor Core</text>
      <text class="core-note" x="57" y="351">FP32 accumulator</text>
      <g text-anchor="end">
        <text class="core-action" x="401" y="330">${dot}</text>
        <text class="core-note" x="401" y="351">Sum over ${axis} = ${length}</text>
      </g>
    </g>
    ${arrow('M230 364V423')}
    ${nv ? globalScale(a, 32, 'M42 201H25Q15 201 15 211V381Q15 391 25 391H30')
         + globalScale(b, 250, 'M418 201H435Q445 201 445 211V381Q445 391 435 391H430')
         : '<text class="wire-type" x="242" y="398">FP32</text>'}
    <g class="cuda output-cast" transform="translate(0 425)">
      <rect x="42" width="376" height="44" rx="10"/>
      <text class="core-name" x="57" y="28">CUDA Cores</text>
      <text class="core-action" x="401" y="28" text-anchor="end">${cast}</text>
    </g>
    ${arrow('M230 470v17')}
    ${matrix(135, 489, out, rows, cols, 'result')}
  </svg>`;
}

export function matmulFoot({ format, product, qat }) {
  const device = isFake(format, qat) ? 'CPU / GPU' : formats[format].device;
  return `<code>${productCall(format, product, qat)}</code>
    <button data-action="support" aria-label="GPU support · ${device}">${device.replace(' or newer', '+')} ${icon('info',15)}</button>`;
}

export function matmulDimensions(product) {
  const { axis } = operations[product];
  return Object.entries(dimensions).map(([name, size]) =>
    `<span aria-current="${name === axis}">${name} = ${size}</span>`
  ).join(' · ');
}

export function matmulPanel(selection) {
  const { format, product, qat = 'real' } = selection;
  return `<section id="matmul" class="card matmul" aria-labelledby="matmul-title">
    <div class="matmul-heading">
      <div>
        <h2 id="matmul-title">Compute precision</h2>
        <div class="matmul-dimensions">${matmulDimensions(product)}</div>
      </div>
      <div class="filters qat-options" role="group" aria-label="Quantization-aware training"${format === 'bf16' ? ' hidden' : ''}>
        ${Object.entries(qatModes).map(([key, label]) =>
          `<button data-qat="${key}" aria-pressed="${key === qat}">${label}</button>`).join('')}
      </div>
    </div>
    <div class="filters matmul-formats" role="group" aria-label="Compute precision">
      ${Object.entries(formats).map(([key, spec]) =>
        `<button data-matmul="${key}" aria-pressed="${key === format}">${spec.label}</button>`).join('')}
    </div>
    <div class="matmul-toolbar">
      <div class="products" role="group" aria-label="Matrix multiplication">
        ${Object.entries(operations).map(([key, op]) =>
          `<button data-product="${key}" aria-pressed="${key === product}">${op.step === 1 ? 'FWD' : 'BWD'} · ${op.out}</button>`).join('')}
      </div>
      <div class="math" aria-live="polite">${matmulFormula(selection)}</div>
    </div>
    <div class="matmul-canvas">${matmulDiagram(selection)}</div>
    <div class="matmul-foot">${matmulFoot(selection)}</div>
  </section>`;
}

export function gpuSupport(link) {
  const source = 'https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/';
  return `<p>All examples start with BF16 activations, weights and incoming gradients. They return BF16 results for Y, dX and dW.</p>
    <h3>BF16 · Ampere or newer</h3>
    <p>${link('torch.mm', 'https://docs.pytorch.org/docs/2.14/generated/torch.mm.html')} takes two BF16 operands directly.</p>
    <h3>Fake Quant QAT · CPU or BF16 GPU</h3>
    <p>${link('Fake quantization', 'https://docs.pytorch.org/ao/stable/workflows/qat.html')} rounds X and W in forward. X̂ and Ŵ denote the values dequantized back to BF16. Backward reuses them with BF16 dY. The straight-through estimator (STE) passes gradients through rounding unchanged.</p>
    <h3>MXFP4 and MXFP8 · RCEIL</h3>
    <p>Both QAT modes share one E8M0 scale per 32 values. Divide the block peak by 6 for E2M1 or 448 for E4M3, then round up to a power of two. For example, an MXFP4 block with a peak of 7.5 uses a scale of 2.</p>
    <h3>Real Quant QAT · Blackwell</h3>
    <p>Each product quantizes both inputs along its reduction axis. Tensor Cores consume the block scales during multiplication. MXFP8 and NVFP4 use ${link('F.scaled_mm', 'https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_mm.html')}.</p>
    <p><b>MXFP8</b> uses E4M3 values with one ${link('E8M0 scale', source + 'ScaledBlas.cpp#L976-L1026')} per 32 values.</p>
    <p><b>NVFP4</b> packs two E2M1 values per byte and uses one E4M3 scale per 16 values. The product of the two ${link('FP32 tensor scales', source + 'ScaledBlas.cpp#L1120-L1173')} rescales the accumulator before the BF16 write.</p>
    <p><b>W MXFP4 × A MXFP8</b> uses PyTorch to pack W as E2M1 and round X and dY to E4M3. QuACK packs the scales. ${link('QuACK GEMM', 'https://github.com/Dao-AILab/quack/blob/v0.6.5/quack/gemm.py')} uses MXFP8 × MXFP4 for Y and dX, and MXFP8 × MXFP8 for dW.</p>
    <p>Only the real W4A8 script requires ${link('quack-kernels 0.6.5', 'https://pypi.org/project/quack-kernels/0.6.5/')}. The first line includes the CUDA 13 installation command.</p>`;
}
