# Anvil

**A deep-learning framework written from scratch in Python**: tensors on the GPU through CuPy, reverse-mode autograd, my own fused CUDA kernels (including FlashAttention forward and backward on tensor cores), fp16 mixed precision with dynamic loss scaling, gradient checkpointing, and AdamW over flat parameter buffers.

To test it end to end, I trained the GPT from my [Kindling](https://github.com/YUStulinu/Kindling) project (14M parameters, Romanian text) on Anvil and compared it with the PyTorch version.

**Speed and memory.** On an RTX 2060, Anvil trains the model **1.6x faster than PyTorch** and uses **45% less memory**. The comparison is with PyTorch's fastest setup, its fused SDPA attention.

**Same results.** From identical initial weights, Anvil's loss stays as close to PyTorch's as PyTorch's stays to itself when you only swap its attention kernel.

![Kindling GPT trained by PyTorch and by Anvil](docs/anvil_vs_torch.png)

| Kindling GPT, 6000 steps, fp16, RTX 2060 | PyTorch (Kindling) | Anvil |
|---|---:|---:|
| final validation loss | 3.652 | 3.615 |
| validation perplexity | 38.6 | 37.2 |
| training time | 15.8 min | **9.4 min** |

The two full runs use different seeds, so different initial weights, batches and dropout masks. The curves therefore agree the way two runs of one framework with different seeds do, not step for step. The step-by-step check is the parity test below.

## Results

### 1. Parity with PyTorch, step by step

`examples/gpt/parity.py` sets up both frameworks the same way:
- Kindling's PyTorch model (run with Kindling's own code) saves its initial weights;
- Anvil loads those weights;
- both train on the same batches, with the same AdamW, schedule and clipping, for 500 steps.

As a control, the script also trains PyTorch against itself. The only change is the attention implementation (manual vs. SDPA), which alters nothing except the floating-point summation order.

| 500 steps, dropout 0 | mean \|Δ loss\| Anvil vs PyTorch | mean \|Δ loss\| PyTorch vs PyTorch (control) | max \|Δ\|, first 10 steps |
|---|---:|---:|---:|
| fp32 | 4.8e-5 | 5.3e-5 | 1.9e-6 |
| fp16 (autocast + loss scaling) | 5.4e-4 | 2.4e-4 | 3.0e-4 |

**fp32.** The losses agree to the last bit or one ulp (~1e-6) for about 370 steps. After that, training amplifies rounding differences chaotically, and Anvil vs. PyTorch drifts apart at the same rate as PyTorch vs. PyTorch.

**fp16.** Anvil uses its own FlashAttention and fused kernels, so it rounds at different points than PyTorch, and the difference stays at the fp16 noise level.

![fp32 parity](docs/parity_fp32.png)

### 2. Throughput and memory

`benchmarks/bench.py` measures one full training step: forward, backward, clipping and AdamW. The setup:
- batch of 32 × 256 tokens, dropout 0.1, on an RTX 2060 (6 GB, Turing);
- each configuration runs 3 times, interleaved, and the best run is reported;
- peak memory is the most memory held by live tensors.

| configuration | tokens/s | ms/step | peak memory |
|---|---:|---:|---:|
| **Anvil fp16, FlashAttention** | **91.6k** | **89** | 1175 MB |
| Anvil fp16, math attention (cuBLAS + fused softmax) | 65.2k | 126 | 1317 MB |
| Anvil fp16, FlashAttention + gradient checkpointing | 70.1k | 117 | **597 MB** |
| Anvil fp32 | 34.1k | 240 | 2213 MB |
| PyTorch 2.11 fp16, Kindling (manual attention) | 46.0k | 178 | 2630 MB |
| PyTorch 2.11 fp16, Kindling + `F.scaled_dot_product_attention` | 58.2k | 141 | 2129 MB |
| PyTorch 2.11 fp32, Kindling (manual attention) | 27.4k | 299 | 3382 MB |

![benchmark](docs/bench.png)

Where the speed comes from:
- **FlashAttention.** It never materialises the 256×256 attention matrices and skips the masked half of the causal mask.
- **Fused kernels.** Fewer passes over the activations: layer norm forward and backward, softmax + cross-entropy, bias + GELU, dropout, and a fused attention operation that reads q/k/v straight out of the qkv projection and writes gradients straight back.
- **fp16 shadow weights** that the optimizer refreshes in the same kernel, so no weight is cast at every step.
- **A whole-model optimizer step in three kernel launches, with no host synchronisation.**

The matrix products themselves are cuBLAS in both frameworks; I measured them at the same TFLOPS.

### 3. Correctness tests

There are 139 tests (`pytest tests`):

- **Every differentiable operation against central differences in float64.** This covers broadcasting arithmetic, reductions, indexing, matmul, softmax, cross-entropy, layer norm, GELU, embedding, RoPE, attention and the fused qkv attention.
- **Operations, AdamW (with clipping) and the LR schedule against PyTorch**, on the CPU and the GPU.
- **Every CUDA kernel against its NumPy twin, in fp32 and fp16.** This includes FlashAttention forward and backward (causal, non-causal, ragged lengths, fewer queries than keys, dropout) and the fused AdamW. Two cases check that both implementations produce the same random masks:
  - flash vs. math attention with dropout;
  - GPU vs. CPU dropout, bit for bit.
- **Module and training-machinery behaviour:**
  - flat buffers leave gradients unchanged;
  - gradient checkpointing gives identical gradients, with dropout replayed from the saved RNG state;
  - the GradScaler skips overflowing steps and backs off;
  - fp16 training tracks fp32 training;
  - serialization round-trips;
  - a tiny GPT learns on the CPU.

CI runs the CPU half on Linux, Windows and macOS. Without a GPU, the NumPy twins are the implementation, and the GPU tests skip themselves.

## What's inside

```
anvil/
  tensor.py          Tensor: data (NumPy or CuPy array), requires_grad, grad; operators
  autograd.py        Function / Node / backward: iterative topological sort, saved state freed per node
  functional.py      ~40 differentiable operations with unbroadcasting
  backend.py         devices: "cpu" (NumPy) and "cuda" (CuPy); CuPy is optional
  kernels/
    _cuda.py         NVRTC compilation of templated kernels (float / __half), warp & block reductions
    softmax.py       row softmax / log-softmax, fp32 accumulation
    cross_entropy.py log-softmax + NLL fused; stores one log-sum-exp per row, never the probabilities
    layernorm.py     forward (optionally emitting fp16) and backward with deterministic dW/dB reduction
    activations.py   GELU (erf / tanh) and bias + GELU fused
    dropout.py       counter-based mask (hash of key and index): regenerated in backward, never stored
    embedding.py     gather forward, atomic scatter-add backward
    rope.py          rotary embeddings on strided input
    attention.py     math path (cuBLAS + fused scale/mask/softmax/dropout) and the fused qkv operation
    flash_attention.py  FlashAttention-2 forward + backward with WMMA tensor cores, fp16
    optim.py         sum of squares, clip/unscale/inf-check coefficient, fused AdamW (+ fp16 shadow)
  nn/                Module, Parameter, Linear, Embedding, LayerNorm, Dropout, GELU, init, flat buffers
  optim/             AdamW, clip_grad_norm, cosine schedule with warmup
  amp.py             autocast and GradScaler (scale, overflow flag, step counter all on the GPU)
  checkpoint.py      gradient checkpointing with RNG and autocast replay
  random.py          one seed for initialisation and dropout keys
  serialization.py   save / load as .npz (no pickle)
examples/gpt/        Kindling's GPT on Anvil: model, training, parity check, curves, text generation
benchmarks/          throughput and memory against PyTorch
tests/               139 tests
```

### Design notes

**Autograd.** Each operation is a `Function` with `forward(ctx, *arrays)` and `backward(ctx, grad)`, written once against the NumPy/CuPy array API.
- `apply` records a `Node` that holds only the graph edges (the node that produced each input, or the leaf itself), never the input tensors. An intermediate result therefore stays alive only if some backward pass saved it, which halved peak memory when I introduced it.
- `backward()` walks the graph iteratively, so deep graphs cannot overflow the stack, and frees each node's saved arrays as soon as that node is done.

**Two implementations per kernel.** Every CUDA kernel has a NumPy twin. The twin runs on the CPU, serves as the reference in the tests, and handles float64 on the GPU.

**Flat buffers.** `AdamW(model)` puts all parameters into one fp32 buffer and all gradients into another; the parameters and gradients become views into them. As a result:
- backward accumulates straight into the gradient buffer;
- `zero_grad` is one memset;
- the global gradient norm is one reduction;
- the update is one kernel.

Clipping, loss-scale unscaling and the inf/NaN check fold into a single multiplier computed on the GPU. An overflowed fp16 step is skipped inside the kernel, and the Adam step counter lives on the GPU too, so a skipped step doesn't advance it. A training step never waits for the host.

**Mixed precision.**
- **What runs in fp16.** Under `autocast()`, matrix products run in fp16 on tensor cores. The master weights, the residual stream, the layer-norm statistics, softmax and cross-entropy stay in fp32: their kernels read fp16 and accumulate in fp32 registers.
- **Weights.** Each matrix product gets an fp16 view of the weights, which the optimizer rewrites in the same pass that updates the fp32 masters.
- **Gradients.** The fp16 gradients are added straight into the fp32 gradient buffer.
- **Loss scaling.** `GradScaler` follows PyTorch's algorithm (2^16 initial scale, ×0.5 on overflow, ×2 after 2000 clean steps).

**Counter-based dropout.** The mask of element *i* is `hash(key, i) >= p`. The forward pass keeps only the 64-bit key, and backward regenerates the mask. Because the mask is a pure function of (key, index):
- FlashAttention and the math path draw the same mask;
- the CPU and the GPU draw bit-identical masks;
- gradient checkpointing replays the masks exactly by restoring the key counter.

**FlashAttention.** The kernel targets head dimensions 16/32/64 in fp16 (Turing and newer); see `anvil/kernels/flash_attention.py`.
- **Forward.** Each block of 4 warps handles 64 queries. Each warp computes S = QKᵀ for 32 keys at a time with WMMA 16×16×16 tensor-core fragments, then folds the result into an online softmax in fp32 registers.
- **Backward.** FlashAttention-2 style: each block owns 64 keys and keeps dK and dV in tensor-core accumulators while it walks over the query tiles, adding dQ with fp32 atomics.
- **Strided I/O.** Inputs and outputs are strided views, so the kernels read q/k/v straight from the fused projection and write the output and the gradients straight into their final layout. No transposes surround the attention.

## Using it

```python
import anvil
import anvil.functional as F
from anvil import nn
from anvil.amp import GradScaler, autocast

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))

model = MLP().to("cuda")
opt = anvil.optim.AdamW(model, lr=1e-3, weight_decay=0.01)   # flattens the parameters
scaler = GradScaler()

for x, y in batches:                                           # Tensors on the GPU
    with autocast():
        loss = F.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    opt.step(max_grad_norm=1.0, scaler=scaler)                 # unscale, clip, inf check, AdamW
    scaler.update()
    opt.zero_grad()
```

Gradient checkpointing: `y = anvil.checkpoint(block, x)`. Saving: `anvil.save(model.state_dict(), "m.npz")`.

## Running it

Requirements: Python 3.10+, NumPy, and for the GPU an NVIDIA card plus the CuPy wheel matching your CUDA toolkit. PyTorch and matplotlib are only needed for the tests against PyTorch and for the plots.

```bash
python -m venv .venv
.venv\Scripts\activate                  # Linux/macOS: source .venv/bin/activate
pip install numpy cupy-cuda13x pytest matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu    # for the comparison tests

python -m pytest tests -q               # 139 tests (the GPU ones skip without CUDA)
```

The GPT example uses Kindling's prepared data (`../Kindling/data`, or set `KINDLING_DATA`):

```bash
# train Kindling's GPT on Anvil (6000 steps, fp16, ~9.5 min on an RTX 2060)
python examples/gpt/train.py --out_dir runs/anvil_base
python examples/gpt/generate.py --ckpt runs/anvil_base/best.npz --prompt "A fost odată ca niciodată"

# step-by-step parity with PyTorch (needs a Python with PyTorch + CUDA, e.g. Kindling's venv)
python examples/gpt/parity.py --torch_python ../Kindling/.venv/Scripts/python.exe --steps 500 --precision fp32 --control

# full-run curves against Kindling's own log
python examples/gpt/compare_curves.py --anvil runs/anvil_base/log.json --torch ../Kindling/runs/base/log.json

# throughput and memory
python benchmarks/bench.py --torch_python ../Kindling/.venv/Scripts/python.exe
```

Useful switches for `train.py`:
- `--precision fp32`;
- `--attn_impl math|flash|auto`;
- `--checkpoint 1`;
- `--pos_emb rope`.

`ANVIL_DISABLE_CUDA=1` forces the CPU path.

Text from the model trained on Anvil (val perplexity 37), prompted with *"A fost odată ca niciodată"*:

> A fost odată ca niciodată să se mătușească și să se întoarcă”. A început să lucreze la un nou album, intitulat Joanne World Tour. După trei luni, albumul a fost lansat pe 27 martie 2011 […] Gaga a colaborat cu producătorii […], care au lucrat la piesele „Born This Way”, „I Get Out of…

The text is fluent but confabulated, as expected from a 14M-parameter model trained on 6M tokens of Romanian Wikipedia.

## Limitations

- **Hardware.** Only NVIDIA GPUs (through CuPy). FlashAttention needs fp16 and a head dimension of 16, 32 or 64; other cases fall back to the math path automatically.
- **Single process.** Eager mode only: no graph compilation, no multi-GPU.
- **Coverage.** The operation set is what Transformers need, not all of NumPy.
- **Python overhead.** The Python interpreter costs around 0.1 ms per operation. With a model this small, the CPU sometimes waits on the GPU rather than the reverse; CUDA graphs would remove that overhead.

## Publishing to GitHub

```bash
cd Anvil
git init                                   # already done if the folder has a .git directory
git add -A
git commit -m "Anvil: a deep-learning framework from scratch"

# create an empty repository named "Anvil" on github.com (no README, no .gitignore), then:
git remote add origin https://github.com/YUStulinu/Anvil.git
git branch -M main
git push -u origin main
```

After later changes: `git add -A && git commit -m "..." && git push`.

## License

MIT

---

[Commit history](https://github.com/YUStulinu/Anvil/commits/main/) · [Contributors](https://github.com/YUStulinu/Anvil/graphs/contributors)
