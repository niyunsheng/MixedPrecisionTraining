import { allocations } from './precision.js';
import { operations } from './matmul.js';

// Use explicit subscripts because the vertical offset of Unicode digits depends on the font.
const beta = index => `β<tspan font-size="70%" font-style="normal" baseline-shift="-0.32em" letter-spacing=".12em">${index}</tspan>`;
const betaPower = index => `${beta(index)}<tspan font-size="70%" dx="-.62em" baseline-shift=".55em">t</tspan>`;
const sub = value => `<tspan baseline-shift="-0.3em" font-size="72%">${value}</tspan>`;

// The horizontal axis follows updated weights to the right, gradients to the left.
export function diagram(c, portrait = false) {
  const tip = portrait ? 'mobile-tip' : 'tip';
  const items = Object.fromEntries(allocations(c).map(item => [item.key, item]));
  const full = c.weight === 'shared';
  const muon = c.optimizer === 'Muon';
  const stateCast = c.m !== c.master;
  const updateLabels = !stateCast ? '' : portrait
    ? `<text class="verb" x="20" y="120">To ${c.master}</text>
       <text class="verb" x="119" y="571">To ${c.m}</text>`
    : `<g text-anchor="middle">
         <text class="verb" x="352" y="174" textLength="48" lengthAdjust="spacingAndGlyphs">To ${c.master}</text>
         <text class="verb" x="352" y="323" textLength="48" lengthAdjust="spacingAndGlyphs">To ${c.m}</text>
       </g>`;
  const math = (x, y, txt, size = 20) =>
    `<text class="math" x="${x}" y="${y}" font-size="${size}" text-anchor="middle">${txt}</text>`;
  function wire(path, both = false) {
    return `<path class="wire" d="${path}" marker-end="url(#${tip})"
      ${both ? `marker-start="url(#${tip})"` : ''}/>`;
  }
  function actionLabel(y, text) {
    return `<text class="verb" x="574" y="${y}" text-anchor="middle">${text}</text>`;
  }
  // All stored tensors use the same allocation key as the byte strip.
  function tensor(key, x, y, width, symbol, label) {
    const { dtype, size } = items[key];
    return `<g class="stored ${key}" data-key="${key}" role="img"
      aria-label="${label}, ${dtype}, ${size} B" transform="translate(${x} ${y})">
      <rect class="tile" width="${width}" height="76" rx="10"/>
      <text class="math symbol" x="14" y="32">${symbol}</text>
      <text class="tile-type" x="${width - 13}" y="30" text-anchor="end">${dtype}</text>
      <text class="tile-label" x="14" y="60">${label}</text>
      <text class="tile-bytes" x="${width - 13}" y="60" text-anchor="end">${size} B</text>
    </g>`;
  }
  function temp(x, y, width, symbol) {
    const w = width / 2;
    return `<g class="temporary" transform="translate(${x} ${y})">
      <rect class="tile" width="${width}" height="76" rx="10" ${symbol === 'W' ? 'stroke-dasharray="5 3"' : ''}/>
      ${math(w, 33, symbol, 24)}
      <text class="tile-type" x="${w}" y="58" text-anchor="middle">BF16</text>
    </g>`;
  }

  function operation(step, x, y, width, height, content) {
    const title = step === 3 ? c.optimizer + ' update' : step === 1 ? 'FWD' : 'BWD';
    const compute = step === 3 ? c.m + ' state' : 'BF16';
    const label = step === 3 ? title : step === 1 ? 'Forward (FWD) computation' : 'Backward (BWD) computation';
    return `<g class="operator" data-steps="${step}" role="group"
        aria-label="${label}" transform="translate(${x} ${y})">
      <rect class="tile" width="${width}" height="${height}" rx="12"/>
      <rect class="stage-num" x="15" y="15" width="26" height="22" rx="5"/>
      <text x="28" y="30.5" text-anchor="middle" class="step-text">0${step}</text>
      <text class="step-name" x="50" y="31.5">${title}</text>
      <text class="compute-dtype" x="${width - 15}" y="31" text-anchor="end">${compute}</text>
      <path d="M15 50H${width-15}" class="rule"/>
      ${content}
    </g>`;
  }

  // Put both bias corrections on the same line so both optimizers fit the same tile.
  function biasCorrection(moment, index, x) {
    return math(x - 35, 138, moment + '̂ ←') +
      math(x + 23, 125, moment) +
      `<path class="fraction" d="M${x - 10} 131h66"/>` +
      math(x + 23, 151, `1 − ${betaPower(index)}`);
  }
  const update = muon
    ? math(145, 79, `m${sub('t')} ← μm${sub('t−1')} + (1 − μ)dW`) +
      math(145, 118, `G ← μm${sub('t')} + (1 − μ)dW`) +
      math(145, 157, `U ← Newton–Schulz${sub('5')}(G)`) +
      math(145, 196, 'W ← (1 − ηλ)W − η′U')
    : math(145, 75, `m ← ${beta(1)}m + (1 − ${beta(1)})dW`) +
      math(145, 103, `v ← ${beta(2)}v + (1 − ${beta(2)})dW²`) +
      biasCorrection('m', 1, 78) + biasCorrection('v', 2, 215) +
      math(105, 189, 'W ← (1 − ηλ)W − η', 20) +
      math(231, 177, 'm̂', 20) + '<path class="fraction" d="M196 183h70"/>' +
      math(231, 204, '√v̂ + ε', 19);

  const model = (x, y, width) => full ? '' : temp(x, y, width, 'W');
  const states = (x, y) => tensor('m',x,y,136,'m','Momentum') +
    (muon ? '' : tensor('v',x+154,y,136,'v','2nd moment'));
  const forward = (x, y) => operation(1,x,y,212,122,math(106,94,operations.fwd.formula,24));
  const backward = (x, y) => operation(2,x,y,212,136,math(106,83,operations.dgrad.formula,21) +
    math(106,115,operations.wgrad.formula,21));

  // Keep tensor positions and scale fixed. Full BF16 bypasses the two cast slots.
  const start = `<svg class="flowchart" viewBox="0 0 ${portrait ? '416 944' : '1200 408'}" role="group"
    aria-label="Precision flow through one linear layer">
    <defs>
      <marker id="${tip}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7"
        orient="auto-start-reverse"><path d="M0 0 10 5 0 10 2 5Z" /></marker>
    </defs>`;

  if (portrait) return `${start}
    <g class="connections">
      ${wire('M27 58H20Q10 58 10 68V664Q10 674 20 674H60',true)}
      ${full ? `
      <path class="wire" d="M102 97V106Q102 116 112 116H249"/>
      ${wire('M249 116H257Q267 116 267 126V133')}
      ${wire('M249 116H325Q335 116 335 126V267Q335 277 325 277H271Q261 277 261 287V295')}
      <circle class="port" cx="249" cy="116" r="3.4"/>` : `
      ${wire('M175 58H243')}
      <text class="verb" x="210" y="48" text-anchor="middle">Cast</text>
      <path class="wire" d="M318 97V106Q318 116 308 116"/>
      ${wire('M308 116H277Q267 116 267 126V133')}
      ${wire('M308 116H325Q335 116 335 126V267Q335 277 325 277H271Q261 277 261 287V295')}
      <circle class="port" cx="308" cy="116" r="3.4"/>`}
      <path class="wire" d="M90 197H100"/>
      ${wire('M100 197H109')}
      ${wire('M100 197V267Q100 277 110 277H150Q160 277 160 287V295')}
      <circle class="port" cx="100" cy="197" r="3.4"/>
      <path class="bridge" d="M329 197h12"/>
      ${wire('M325 197H343')}
      ${wire('M345 366H327')}
      ${wire('M282 435V464')}
      ${full ? wire('M111 366H69Q59 366 59 376V464') : `
      ${wire('M111 366H92')}
      ${wire('M59 405V464')}
      <text class="verb" x="70" y="449">To FP32</text>`}
      ${wire('M107 544V588')}
      ${updateLabels}
      ${wire('M131 813V845',true)}
      ${muon ? '' : wire('M285 813V845',true)}
    </g>
    ${tensor('master',30,20,144,'W','Master')}
    ${model(246,20,144)}
    ${temp(29,159,60,'X')}
    ${forward(112,136)}
    ${temp(346,159,60,'Y')}
    ${temp(346,328,60,'dY')}
    ${backward(112,298)}
    ${temp(244,467,76,'dX')}
    ${full ? '' : temp(29,328,60,'dW')}
    ${tensor('grad',35,467,144,'dW', 'Main grad')}
    ${operation(3,63,591,290,219,update)}
    ${states(63,848)}
  </svg>`;

  return `${start}
    <g class="connections">
      ${wire('M100 115V150',true)}
      ${muon ? '' : wire('M254 115V150',true)}
      ${stateCast ? wire('M325 184H379') + wire('M379 200H325') : wire('M325 188H379', true)}
      ${full ? '' : `${wire('M527 188H621')}
      ${actionLabel(177, 'Cast')}
      ${wire('M623 334H529')}
      ${actionLabel(323, 'To FP32')}`}
      ${wire('M381 334H325')}
      ${updateLabels}
      <path class="wire" d="M761 74H807"/>
      ${wire('M807 74H827')}
      ${wire('M807 74V196Q807 206 817 206H970Q980 206 980 216V233')}
      <path class="bridge" d="M800 128h14"/>
      <path class="wire" d="M${full ? 527 : 761} 188H775"/>
      ${wire('M775 188Q785 188 785 178V138Q785 128 795 128H827')}
      ${wire('M775 188Q785 188 785 198V210Q785 220 795 220H872Q882 220 882 230V233')}
      <circle class="port" cx="807" cy="74" r="3.4"/>
      <circle class="port" cx="775" cy="188" r="3.4"/>
      ${wire('M1043 97H1087')}
      ${wire('M1043 256H1087')}
      ${wire('M1089 352H1045')}
      ${wire(full ? 'M829 334H529' : 'M829 334H763')}
    </g>
    ${states(32,36)}
    ${operation(3, 32, 153, 290, 219, update)}
    ${tensor('master',382,150,144,'W','Master')}
    ${tensor('grad',382,296,144,'dW', 'Main grad')}
    ${model(624,150,136)}
    ${full ? '' : temp(624,296,136,'dW')}
    ${temp(624,36,136,'X')}
    ${forward(830,36)}
    ${backward(830,236)}
    ${temp(1090,59,82,'Y')}
    ${temp(1090,218,82,'dX')}
    ${temp(1090,314,82,'dY')}
  </svg>`;
}
