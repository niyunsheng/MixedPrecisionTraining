# Mixed Precision Training

[Open the interactive demo](https://niyunsheng.github.io/MixedPrecisionTraining/) to compare training memory in **bytes per parameter** and trace BF16, MXFP8 and NVFP4 matrix multiplication.

## Local preview

For a fresh checkout, run `npm ci` with Node.js 22 or newer. Use `npm run build` to generate the standalone file or `npm run dev` to serve [the local preview](http://127.0.0.1:5192/). Run `npm test` to check the calculations and preview. The built `site/index.html` also works offline.

- On the left, select a column for the master weight, gradient and optimizer state. Choose **AdamW** or **Muon**. The byte count, diagram and runnable PyTorch script update together.
- On the right, **Compute precision** shows an independent matrix multiplication. Choose BF16, MXFP8 or NVFP4, then select Y, dX or dW. The blocks stay in place as the reduction axis and group count change. A highlighted row and column produce the highlighted output cell. The matching PyTorch call appears below the diagram and is highlighted in the script.
- On narrow screens, switch between **Training** and **Compute** in the top navigation. Both views retain their settings.
- Read the forward, backward and optimizer equations directly in the diagram. Hover over a colored tensor or select its segment in the memory bar to inspect storage.
- **Copy link** captures the current preset and settings in the URL. A local preview link stays local.

## PyTorch examples

The page includes six training scripts and three matrix multiplication scripts. Copy or download the complete script under either diagram, even offline. The panels scroll independently and remember your position as you switch settings.

### Matrix multiplication

The same six BF16 tensors appear in all three examples. Forward computes `Y = X @ W.T`. Backward computes `dX = dY @ W` and `dW = dY.T @ X`. The scripts use M = 256, N = 384 and K = 512 so every orientation fills whole scale tiles.

The upper CUDA Cores box shows how the scripts quantize each input tensor `T`. Each block `Tᵢ` has an absolute maximum `aᵢ`. MXFP8 rounds the block scale up to a power of two. NVFP4 computes one FP32 global scale `g` per input tensor and one E4M3 scale `sᵢ` per block. The global scales follow the dashed paths to the output conversion.

| Example | PyTorch call | Temporary operands | GPU |
| --- | --- | --- | --- |
| [BF16 · Y](https://niyunsheng.github.io/MixedPrecisionTraining/?matmul=bf16) | `torch.mm` | BF16 inputs directly | Ampere or newer |
| [MXFP8 · dX](https://niyunsheng.github.io/MixedPrecisionTraining/?matmul=mxfp8&product=dgrad) | `F.scaled_mm` | E4M3 with one E8M0 scale per 32 values | Blackwell |
| [NVFP4 · dW](https://niyunsheng.github.io/MixedPrecisionTraining/?matmul=nvfp4&product=wgrad) | `F.scaled_mm` | E2M1 with one E4M3 scale per 16 values and one FP32 global scale per operand | Blackwell |

The two scaled examples quantize each operand along the current reduction axis before calling [`F.scaled_mm`](https://docs.pytorch.org/docs/2.14/generated/torch.nn.functional.scaled_mm.html). Both return BF16 directly. The NVFP4 example uses deterministic rounding and 1D blocks. It passes [both scale types](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/ScaledBlas.cpp#L1120-L1173) and packs two FP4 values per byte. All three scripts ran on SM 120 with PyTorch 2.14.1+cu130.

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
