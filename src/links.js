import { isFake, operations, readMatmul } from './matmul.js';
import { trainingProfile } from './training.js';

export function readSelection(search) {
  let params = new URLSearchParams(search);
  // Retired pages also used "op=pytorch". Their links should open the home page without a dialog.
  if (params.has('profile') || params.has('gemm')) params = new URLSearchParams();

  const pipeline = trainingProfile(params.get('training'), params.get('optimizer'));
  const matmul = readMatmul(params);
  const op = params.get('op');
  const productLink = Object.hasOwn(operations, op);
  if (productLink) matmul.product = op;
  const showCode = op === 'pytorch';
  const computeTab = !showCode && (params.get('panel') === 'compute' ||
    (!params.has('panel') && !params.has('training') && (productLink || params.has('matmul') || params.has('product'))));
  return { pipeline, matmul, computeTab, showCode };
}

export function selectionUrl(href, { pipeline, matmul, computeTab, showCode }, singleColumn) {
  const url = new URL(href);
  const { config } = pipeline;
  url.search = '';
  if (config.training !== 'mixed') url.searchParams.set('training', config.training);
  if (config.optimizer === 'Muon') url.searchParams.set('optimizer', 'Muon');
  if (matmul.format !== 'bf16') url.searchParams.set('matmul', matmul.format);
  if (isFake(matmul.format, matmul.qat)) url.searchParams.set('qat', matmul.qat);
  if (matmul.product !== 'fwd') url.searchParams.set('product', matmul.product);
  if (singleColumn) {
    if (computeTab) url.searchParams.set('panel', 'compute');
    else if (matmul.format !== 'bf16' || matmul.product !== 'fwd') url.searchParams.set('panel', 'training');
  }
  if (showCode) url.searchParams.set('op', 'pytorch');
  return url.href;
}
