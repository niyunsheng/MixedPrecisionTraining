// Only tensors that persist through the optimizer step count toward B/param.
export const categories = {
  master: 'Master weight',
  grad: 'Main gradient',
  m: 'Momentum',
  v: 'Second moment',
};

const bytes = { FP32: 4, BF16: 2 };

export function allocations(config) {
  const keys = config.optimizer === 'AdamW' ? ['master', 'grad', 'm', 'v'] : ['master', 'grad', 'm'];
  return keys.map(key => ({ key, dtype: config[key], size: bytes[config[key]] }));
}

export function total(config) {
  return allocations(config).reduce((sum, item) => sum + item.size, 0);
}
