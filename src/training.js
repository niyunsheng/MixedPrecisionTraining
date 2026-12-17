import { total } from './precision.js';

const trainingModes = {
  mixed: { label: 'FP32 storage', master: 'FP32', state: 'FP32', prefix: 'mixed-bf16' },
  'bf16-state': { label: 'FP32 weights + BF16 state', master: 'FP32', state: 'BF16', prefix: 'bf16-state' },
  full: { label: 'Full BF16', master: 'BF16', state: 'BF16', prefix: 'full-bf16' },
};
const optimizers = ['AdamW', 'Muon'];

// Each mode stores one weight and a matching gradient. A BF16 cast for the
// linear layer lives only through backward when the master weight is FP32.
export const pipelines = Object.entries(trainingModes).flatMap(([training, mode]) =>
  optimizers.map(optimizer => ({
    id: `${mode.prefix}-${optimizer.toLowerCase()}`,
    name: `${mode.label} + ${optimizer}`,
    config: {
      training, optimizer,
      weight: mode.master === 'FP32' ? 'temporary' : 'shared', master: mode.master,
      grad: mode.master, m: mode.state, v: mode.state,
    },
  }))
);

export function trainingProfile(mode, optimizer) {
  const training = Object.hasOwn(trainingModes, mode) ? mode : 'mixed';
  const name = optimizer?.toLowerCase() === 'muon' ? 'Muon' : 'AdamW';
  return pipelines.find(p => p.config.training === training && p.config.optimizer === name);
}

const torchDtype = { FP32: 'torch.float32', BF16: 'torch.bfloat16' };

// Show casts only at the boundary between FP32 weights and BF16 state.
function optimizerStep({ optimizer, master, m }) {
  const cast = master !== m;
  const grad = cast ? 'master.grad.bfloat16()' : 'master.grad';
  const forWeight = value => cast ? `${value}.float()` : value;
  const momentum = `m = torch.zeros_like(master, dtype=${torchDtype[m]})`;
  if (optimizer === 'AdamW') return `@torch.no_grad()
def adamw_step(master, m, v, step, lr=1e-3, decay=0.01):
    beta1, beta2 = 0.9, 0.999
    g = ${grad}
    m.lerp_(g, 1 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    m_hat = ${forWeight('m')} / (1 - beta1**step)
    v_hat = ${forWeight('v')} / (1 - beta2**step)
    master.mul_(1 - lr * decay).addcdiv_(m_hat, v_hat.sqrt() + 1e-8, value=-lr)

${momentum}
v = torch.zeros_like(m)
adamw_step(master, m, v, step=1)`;

  return `@torch.no_grad()
def muon_step(master, m, lr=1e-3, decay=0.01):
    mu = 0.95
    g = ${grad}
    m.lerp_(g, 1 - mu)
    u = g.lerp(m, mu)  # Nesterov direction using the updated momentum.
    u = u / u.norm().clamp_min(1e-7)
    for _ in range(5):
        a = u @ u.T
        u = 3.4445 * u + (-4.775 * a + 2.0315 * (a @ a)) @ u
    # For this square matrix the shape adjustment is 1.
    master.mul_(1 - lr * decay).add_(${forWeight('u')}, alpha=-lr)

${momentum}
muon_step(master, m)`;
}

export function trainingExample({ id, name, config }) {
  const castWeight = config.weight === 'temporary';
  const adam = config.optimizer === 'AdamW';
  const script = `# ${name} · One linear layer
import torch
import torch.nn.functional as F

torch.manual_seed(7)
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = ${torchDtype[config.master]}
master = torch.nn.Parameter(torch.randn(128, 128, device=device, dtype=dtype))

x = torch.randn(256, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
dy = torch.randn_like(x)
${castWeight ? '# Autograd casts dW back to FP32 for the master gradient.' : '# The same BF16 weight serves the layer and the optimizer.'}
y = F.linear(x, ${castWeight ? 'master.bfloat16()' : 'master'})
y.backward(dy)

${optimizerStep(config)}

# Count the parameter, its gradient and the per-parameter optimizer state.
assert master.dtype == master.grad.dtype == dtype
assert m.dtype == ${adam ? 'v.dtype == ' : ''}${torchDtype[config.m]}
tensors = (master, master.grad, m${adam ? ', v' : ''})
bytes_per_param = sum(t.nbytes for t in tensors) / master.numel()
assert bytes_per_param == ${total(config)}
print(bytes_per_param, "B/param")
`;
  return { filename: id + '.py', script };
}

export function pipelineHeading(config) {
  return `<div class="pipeline-heading">
    <h2 id="flow-title">Training pipeline</h2>
    <div class="filters" role="group" aria-label="Optimizer">
      ${optimizers.map(name =>
        `<button data-optimizer="${name}" aria-pressed="${name === config.optimizer}">${name}</button>`).join('')}
    </div>
  </div>
  <div class="precision-options" role="group" aria-label="Training precision">
    <div aria-hidden="true"><span>Master weight</span><span>Gradient</span><span>Optimizer state</span></div>
    ${Object.entries(trainingModes).map(([key, { master, state }]) =>
      `<button data-training="${key}" aria-pressed="${key === config.training}"
        aria-label="Master weight ${master}, gradient ${master}, optimizer state ${state}">
        <span>${master}</span><span>${master}</span><span>${state}</span>
      </button>`).join('')}
  </div>`;
}
