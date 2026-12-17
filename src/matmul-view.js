import { dimensions, formats, operands, operations, productCall } from './matmul.js';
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
function scaleEquations(nv) {
  const exponent = '<tspan baseline-shift="super" font-size="75%">eᵢ</tspan>';
  const rows = [
    ['Block peak', 'aᵢ = max |Tᵢ|'],
    nv ? ['Global scale', 'g = max(max |T|, 10⁻¹²) / (448 × 6)']
       : ['Exponent', 'eᵢ = ⌈log₂(max(aᵢ, 10⁻¹²) / 448)⌉'],
    ['Block scale', nv ? 'sᵢ = E4M3(clamp(aᵢ/(6g), 2⁻⁹, 448))' : `sᵢ = 2${exponent}`],
    ['Values', nv ? 'qᵢ = E2M1(Tᵢ / (g · sᵢ))' : 'qᵢ = E4M3(Tᵢ / sᵢ)'],
  ];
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

export function matmulDiagram({ format, product }) {
  const { dtype, block, scale, label } = formats[format];
  const { formula, a, b, out, axis } = operations[product];
  const [left, right] = operands(product).map(({ name, transpose }) => transpose ? name + 'ᵀ' : name);
  const [rows, cols] = axes[out];
  const nv = format === 'nvfp4';
  const length = dimensions[axis];
  const cast = nv ? `acc × ${globalSymbol(a)} × ${globalSymbol(b)} → BF16` : 'Round FP32 to BF16';
  const rescale = nv ? `Multiply by the FP32 global scales of ${a} and ${b}, then round to BF16.` : cast + '.';
  const dot = block ? 'Block-scaled MMA' : 'BF16 × BF16';
  const groups = block ? `${axis} / ${block} = ${length / block} groups` : '';
  const quant = block ? `${scale} scale per ${block} ${dtype} values${nv ? ' · FP32 global scale per tensor' : ''}` : '';
  const rule = nv
    ? 'For each tensor, divide the absolute maximum floored at 1e-12 by the product of 448 and 6 for the FP32 global scale. Divide each block peak by 6 times that scale, clamp to [2⁻⁹, 448] and round to E4M3.'
    : 'Divide each block peak floored at 1e-12 by 448 and round up to a power of two for the E8M0 scale.';
  const desc = `${formula}. Both inputs are BF16. ${block ? `Quantize along ${axis}. ${groups}. ${quant}. ${rule}` : ''}
    ${label} Tensor Core matrix multiply with an FP32 accumulator. Sum over ${axis} = ${length}. ${rescale} Output ${out} is BF16.`;
  // All formats use the same coordinates. Direct paths skip the optional scale steps.
  return `<svg class="compute-flow matmul-map" viewBox="0 0 460 564" role="img" aria-label="${desc}">
    <defs>${marker('data')}${marker('scale')}</defs>
    ${matrix(22, 7, left, rows, axis, 'left')}
    <text x="230" y="51" text-anchor="middle" class="multiply-sign">×</text>
    ${matrix(248, 7, right, axis, cols, 'right')}
    ${arrow(`M117 82V${block ? 102 : 303}`)}
    ${arrow(`M343 82V${block ? 102 : 303}`)}
    ${block ? `<g class="cuda quantization">
      <rect x="42" y="104" width="376" height="161" rx="10"/>
      <text class="core-name" x="57" y="126">CUDA Cores</text>
      <text class="core-note" x="57" y="146">Per input tensor T</text>
      <text class="core-action" x="401" y="126" text-anchor="end">Quantize along ${axis}</text>
      <text class="core-note" x="401" y="146" text-anchor="end">${groups}</text>
      <path class="scale-rule" d="M57 155H403"/>
      ${scaleEquations(nv)}
    </g>
    ${arrow('M86 266V303')}${arrow('M374 266V303')}
    ${arrow('M153 266V303',true)}${arrow('M307 266V303',true)}
    <g text-anchor="middle">
      <text class="wire-type" x="118" y="290">${dtype}</text>
      <text class="scale-type" x="230" y="290">${scale} block scales</text>
      <text class="wire-type" x="342" y="290">${dtype}</text>
    </g>` : '<text class="core-note" x="230" y="197" text-anchor="middle">Direct BF16 inputs</text>'}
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

export function matmulFoot({ format, product }) {
  const { device } = formats[format];
  return `<code>${productCall(format, product)}</code>
    <button data-action="support" aria-label="GPU support · ${device}">${device.replace(' or newer', '+')} ${icon('info',15)}</button>`;
}

export function matmulDimensions(product) {
  const { axis } = operations[product];
  return Object.entries(dimensions).map(([name, size]) =>
    `<span aria-current="${name === axis}">${name} = ${size}</span>`
  ).join(' · ');
}

export function matmulPanel({ format, product }) {
  return `<section id="matmul" class="card matmul" aria-labelledby="matmul-title">
    <div class="matmul-heading">
      <div>
        <h2 id="matmul-title">Compute precision</h2>
        <div class="matmul-dimensions">${matmulDimensions(product)}</div>
      </div>
      <div class="filters" role="group" aria-label="Compute precision">
        ${Object.entries(formats).map(([key, spec]) =>
          `<button data-matmul="${key}" aria-pressed="${key === format}">${spec.label}</button>`).join('')}
      </div>
    </div>
    <div class="matmul-toolbar">
      <div class="products" role="group" aria-label="Matrix multiplication">
        ${Object.entries(operations).map(([key, op]) =>
          `<button data-product="${key}" aria-pressed="${key === product}">${op.step === 1 ? 'FWD' : 'BWD'} · ${op.out}</button>`).join('')}
      </div>
      <div class="math" aria-live="polite">${operations[product].formula}</div>
    </div>
    <div class="matmul-canvas">${matmulDiagram({ format, product })}</div>
    <div class="matmul-foot">${matmulFoot({ format, product })}</div>
  </section>`;
}

export function gpuSupport(link) {
  const source = 'https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/';
  return `<p>All three examples start with BF16 activations, weights and incoming gradients. They return BF16 results for Y, dX and dW. PyTorch chooses the kernels for your GPU.</p>
    <h3>BF16 · Ampere or newer</h3>
    <p>${link('torch.mm', 'https://docs.pytorch.org/docs/2.14/generated/torch.mm.html')} takes two BF16 operands directly.</p>
    <h3>MXFP8 and NVFP4 · Blackwell</h3>
    <p>Both examples use ${link('F.scaled_mm', 'https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_mm.html')} with prequantized operands. The scripts ran on SM 120 with PyTorch 2.14.1+cu130. The Tensor Core consumes the block scales during multiplication.</p>
    <p><b>MXFP8</b> uses E4M3 values with one ${link('E8M0 scale', source + 'ScaledBlas.cpp#L976-L1026')} per 32 values.</p>
    <p><b>NVFP4</b> packs two E2M1 values per byte and uses one E4M3 scale per 16 values. The product of the two ${link('FP32 tensor scales', source + 'ScaledBlas.cpp#L1120-L1173')} rescales the accumulator before the BF16 write.</p>`;
}
