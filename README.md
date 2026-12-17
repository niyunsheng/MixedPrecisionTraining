# Mixed Precision Training

[Open the interactive demo](https://niyunsheng.github.io/MixedPrecisionTraining/) to compare training memory in **bytes per parameter** and trace matrix multiplication in BF16, MXFP8, NVFP4 or **W MXFP4 × A MXFP8** (W4A8).

## Local preview

For a fresh checkout, run `npm ci` with Node.js 22 or newer. Use `npm run build` to generate the standalone file or `npm run dev` to serve [the local preview](http://127.0.0.1:5192/). Run `npm test` to check the calculations and preview. The built `site/index.html` also works offline.

- On the left, select a column for the master weight, gradient and optimizer state. Choose **AdamW** or **Muon**. The byte count, diagram and runnable PyTorch script update together.
- On the right, choose a **Compute precision** and select Y, dX or dW. Each quantized format offers **Real Quant QAT** (default) and **Fake Quant QAT**. The diagram, highlighted call and downloadable script update together. Compute settings leave the training panel and its byte count unchanged.
- On narrow screens, switch between **Training** and **Compute** in the top navigation. Both views retain their settings.
- Read the forward, backward and optimizer equations directly in the diagram. Hover over a colored tensor or select its segment in the memory bar to inspect storage.
- **Copy link** captures the current preset and settings in the URL. A local preview link stays local.

## PyTorch examples

The page includes six training scripts and seven matrix multiplication scripts. Copy or download the complete script under either diagram, even offline. The panels scroll independently and remember your position as you switch settings.

### Matrix multiplication

The examples start with BF16 activations X, weights W and incoming gradients dY. They return BF16 outputs Y, dX and dW. The scripts use M = 256, N = 384 and K = 512 so every orientation fills whole scale tiles. The [BF16 example](https://niyunsheng.github.io/MixedPrecisionTraining/?matmul=bf16) uses `torch.mm` directly on Ampere or newer GPUs.

**Real Quant QAT** quantizes each operand along the current reduction axis. Tensor Cores consume the low-precision values and block scales. The table gives the two input formats in multiplication order.

| Compute precision | Y = X @ W.T · K | dX = dY @ W · N | dW = dY.T @ X · M |
| --- | --- | --- | --- |
| [MXFP8](https://niyunsheng.github.io/MixedPrecisionTraining/?matmul=mxfp8&product=dgrad) | MXFP8 × MXFP8 | MXFP8 × MXFP8 | MXFP8 × MXFP8 |
| [NVFP4](https://niyunsheng.github.io/MixedPrecisionTraining/?matmul=nvfp4&product=wgrad) | NVFP4 × NVFP4 | NVFP4 × NVFP4 | NVFP4 × NVFP4 |
| [W4A8](https://niyunsheng.github.io/MixedPrecisionTraining/?matmul=w4a8) | MXFP8 × MXFP4 | MXFP8 × MXFP4 | MXFP8 × MXFP8 |

**[Fake Quant QAT](https://niyunsheng.github.io/MixedPrecisionTraining/?matmul=w4a8&qat=fake)** quantizes X and W along K once and dequantizes them to BF16. All three products use `torch.mm`. Forward computes `X̂ @ Ŵ.T`. Backward reuses the saved values in `dY @ Ŵ` and `dY.T @ X̂`, with dY in BF16. A straight-through estimator passes gradients through rounding. Each script checks both explicit gradients against autograd.

Both QAT modes use **RCEIL** for MXFP4 and MXFP8. Each block of 32 values shares an E8M0 scale. The scripts compute `2 ** ceil(log2(max(amax, 1e-12) / R))`, where `R` is 6 for E2M1 and 448 for E4M3. For example, an MXFP4 block with a peak of 7.5 gets a scale of 2.

NVFP4 uses E2M1 with one E4M3 scale per 16 values and one FP32 global scale per tensor. In real mode, the dashed paths show where the global scales rescale the accumulator. In fake mode, dequantization applies both scales before multiplication.

The real examples target Blackwell. MXFP8 and NVFP4 use [`F.scaled_mm`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_mm.html). W4A8 uses PyTorch to quantize the inputs and pack the FP4 values. QuACK packs the scales and runs [GEMM](https://github.com/Dao-AILab/quack/blob/v0.6.5/quack/gemm.py) directly on the quantized inputs. This keeps RCEIL consistent with the fake example, since [QuACK 0.6.5's `to_mxfp4`](https://github.com/Dao-AILab/quack/blob/v0.6.5/quack/blockscaled/quantize.py#L285-L305) uses FLOOR. For dW, `w4=False` selects MXFP8 for X.

Only the W4A8 Real Quant QAT script needs this extra package for CUDA 13.

```sh
python -m pip install 'quack-kernels[cu13]==0.6.5'
```

All seven compute scripts ran on SM 120 with PyTorch 2.14.1+cu130. The three fake scripts also ran on CPU. The W4A8 kernels were cross-compiled for SM 100 and SM 103 and still need hardware validation on those devices.

### Training pipeline

The left example trains a 128 × 128 matrix with `F.linear` and autograd. It checks the dtype and size of the master weight, its gradient and the per-parameter optimizer buffers after one step. Scalar counters, activations and temporary workspace are excluded.

| Master weight | Gradient | Optimizer state | AdamW · two moments | Muon · one momentum buffer |
| --- | --- | --- | --- | --- |
| FP32 | FP32 | FP32 | [16 B/param](https://niyunsheng.github.io/MixedPrecisionTraining/) | [12 B/param](https://niyunsheng.github.io/MixedPrecisionTraining/?optimizer=Muon) |
| FP32 | FP32 | BF16 | [12 B/param](https://niyunsheng.github.io/MixedPrecisionTraining/?training=bf16-state) | [10 B/param](https://niyunsheng.github.io/MixedPrecisionTraining/?training=bf16-state&optimizer=Muon) |
| BF16 | BF16 | BF16 | [8 B/param](https://niyunsheng.github.io/MixedPrecisionTraining/?training=full) | [6 B/param](https://niyunsheng.github.io/MixedPrecisionTraining/?training=full&optimizer=Muon) |

The first two configurations cast the master weight to BF16 for the linear layer. Autograd converts its gradient back to FP32. The last configuration uses the BF16 master weight directly.

All six scripts implement `adamw_step` or `muon_step` directly with PyTorch tensor operations. AdamW updates two moments and applies bias correction. Muon uses one momentum buffer, a Nesterov direction and five Newton–Schulz iterations. The middle configuration casts the gradient to BF16 for the state update and converts the moments or Muon direction back to FP32 for the weight update.

All six scripts passed on CPU and CUDA with PyTorch 2.14.1. The byte counts above cover the tensors that persist through the optimizer step.

## GitHub Pages

The [Pages workflow](.github/workflows/pages.yml) runs tests, builds the site and publishes `site/` on every push to `main` or manual run.
