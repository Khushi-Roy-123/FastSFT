# Low-Level Triton Kernels

Every kernel in `fastsft/kernels/` follows the same engineering contract:

- **fp32 accumulation** for numerical stability when inputs are `bf16` or `fp16`.
- **Exact analytical backward pass** in a custom `torch.autograd.Function`.
- **Zero hidden temporary allocations** where memory bandwidth dominates.
- **Automatic PyTorch fallback** on CPU or unsupported tensor ranks/dimensions.

---

## 1. Fused RMSNorm (`fastsft/kernels/rmsnorm.py`)

### Math

For each row $x \in \mathbb{R}^{N}$ and scale vector $w \in \mathbb{R}^{N}$:

$$
r = \frac{1}{\sqrt{\frac{1}{N}\sum_{j=1}^{N} x_j^2 + \varepsilon}}, \qquad
y_j = x_j \cdot r \cdot w_j
$$

Given upstream gradient $dy \in \mathbb{R}^{N}$:

$$
\hat{x}_j = x_j r, \qquad
m_j = dy_j w_j, \qquad
c = \frac{1}{N}\sum_{k=1}^{N} m_k \hat{x}_k
$$

$$
dx_j = r \cdot (m_j - \hat{x}_j c), \qquad
dw_j = \sum_{i=1}^{M} dy_{i,j} \hat{x}_{i,j}
$$

### Why it beats PyTorch eager

- Eager PyTorch launches 6+ separate elementwise/reduction kernels (`pow`, `mean`, `add`, `rsqrt`, `mul`, `mul`) and saves full intermediate fp32 tensors (`x_fp32`, `x^2`, `x_norm`) for backward.
- Our Triton kernel computes the full forward pass in **1 launch**, reads `x` once from HBM, and saves **only the 1D `rstd` scalar vector** (4 bytes per row).
- Backward uses a **grid-stride deterministic 2-stage reduction** (`dw_part` of shape `(num_progs, N)` summed once) to avoid `atomic_add` contention across SMs.

---

## 2. Fused SwiGLU (`fastsft/kernels/swiglu.py`)

### Math

$$
s = \sigma(g) = \frac{1}{1 + e^{-g}}, \qquad
\text{silu}(g) = g \cdot s, \qquad
y = \text{silu}(g) \cdot u
$$

$$
du = dy \cdot \text{silu}(g), \qquad
dg = dy \cdot u \cdot \left(s + \text{silu}(g)(1 - s)\right)
$$

### Explicit VRAM vs Speed knob

| Mode | Saved for backward | Extra compute in backward | Use when |
|---|---|---|---|
| `fused_recompute` | `(g, u)` | Recompute `sigmoid(g)` and `g * sig` in registers | Memory-bound GPUs (8 to 24 GB) |
| `fused_cache` | `(g, u, silu_g)` | Read `silu_g` directly | Compute-bound runs with spare VRAM |
| `eager` | Standard PyTorch autograd | None (multiple kernel launches) | Debugging / baseline |

---

## 3. Fused GQA-Aware RoPE (`fastsft/kernels/rope.py`)

### Math

Uses the Llama / GPT-NeoX half-split convention on $(B, H, S, D)$:

$$
\begin{bmatrix} o_1 \\ o_2 \end{bmatrix}
=
\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}
$$

Because $R(\theta)$ is orthogonal ($R(\theta)^\top = R(-\theta)$), the backward pass is the **exact same Triton kernel** with `BACKWARD=True` (negating $\sin\theta$).

### Implementation highlights

- **Joint Q and K launch:** One program rotates *all* query heads and key heads for a `(batch, position)` pair, supporting Grouped-Query Attention (`n_hk != n_hq`).
- **Cos/sin loaded once per `(b, s)`:** Reused across every head in registers.
- **Safe `inplace=True`:** Only calls `ctx.mark_dirty()` on tensors that actually share storage with the input (handles non-contiguous `.transpose(1, 2)` views safely).

---

## 4. Fused Online-Softmax Cross-Entropy & Chunked Linear+CE (`fastsft/kernels/cross_entropy.py`)

### Why this is the #1 VRAM optimization in SFT

For large vocabularies (e.g. Llama `32k`, Qwen `152k`), naive `F.cross_entropy(hidden @ W.T, targets)` allocates the entire `(B * T, V)` logits matrix in fp32 plus its softmax/gradient buffers:

$$
\text{Bytes}_{\text{naive}} \approx 2 \times (B \cdot T \cdot V) \times 4
$$

At $B \cdot T = 2048$, $V = 151{,}936$, that is **~2.49 GB just for logits and gradients** (and **~4.98 GB** at $B \cdot T = 4096$).

### Online Log-Sum-Exp Pass

Each Triton program processes one token row in vocabulary tiles of size `BLOCK_V` (`2048` or `4096`):

$$
m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}}), \qquad
l_{\text{new}} = l_{\text{old}} e^{m_{\text{old}} - m_{\text{new}}} + \sum_{j \in \text{tile}} e^{x_j - m_{\text{new}}}
$$

$$
\text{lse} = m + \log(l), \qquad
\mathcal{L}_i = \text{lse} - x_{y_i}
$$

Pass 2 writes the exact gradient **in-place** without allocating a softmax tensor:

$$
\frac{\partial \mathcal{L}}{\partial x_j} = \frac{1}{N_{\text{valid}}}\left(e^{x_j - \text{lse}} - \mathbb{1}[j = y_i]\right)
$$

When `softcap > 0` (e.g. Gemma-style models), $x$ is transformed as $x_c = s \cdot \tanh(x / s)$ and the gradient includes the exact chain-rule factor $1 - \tanh^2(x / s)$.

When `label_smoothing` $\alpha \in [0, 1)$ is enabled:

$$
\mathcal{L}_i = \text{lse}_i - (1 - \alpha) x_{i, y_i} - \frac{\alpha}{V}\sum_{j=1}^{V} x_{i, j}, \qquad
\frac{\partial \mathcal{L}_i}{\partial x_{i, j}} = \frac{1}{N_{\text{valid}}}\left(p_{i,j} - (1 - \alpha)\mathbb{1}[j = y_i] - \frac{\alpha}{V}\right)
$$

Passing **`inplace=True`** to `fast_cross_entropy` overwrites `logits` directly with `dlogits` during backward, eliminating the extra `(M, V)` allocation. On an RTX 5050 8 GB at `2x512x151936`, this cuts latency to **`3.156 ms` (`9.6x` faster than eager, `0.92x` Unsloth)** and peak VRAM to **`296.8 MB` (`2.0x` less than Unsloth, `7.0x` less than eager)**.

### Chunked Linear + Cross-Entropy (`fast_linear_cross_entropy`)

Chunks along the token axis with size `ce_chunk_size`:

1. Computes only `(chunk_size, V)` logits at a time.
2. Fast-skips chunks where **every** target is `ignore_index` (common in completion-only SFT where prompts are masked with `-100`).
3. Overwrites `logits_c` **in-place** with `dlogits_c` and immediately accumulates `dh` and `dw` via `addmm_`.
4. Frees `logits_c` before moving to the next chunk.

Setting `recompute_logits=True` (default in `balanced` / `low_vram`) avoids storing `dh` and `dw` across the full forward graph by recomputing chunk logits during backward. Setting `recompute_logits=False` executes the gradient accumulation during forward for higher throughput.

---

## 5. Analytic-Backward LoRA (`fastsft/kernels/lora.py`)

For `y = x W^T + scale * (x A^T) B^T + bias`:

$$
h = x A^\top \in \mathbb{R}^{N \times r}, \qquad
dy_B = dy\, B \in \mathbb{R}^{N \times r}
$$

$$
dx = dy\, W + \text{scale}\,(dy_B A), \qquad
dA = \text{scale}\,(dy_B^\top x), \qquad
dB = \text{scale}\,(dy^\top h)
$$

- Eliminates intermediate autograd nodes between `x @ A^T`, `h @ B^T`, scaling, and addition.
- Uses **in-place `addmm_`** to fuse the base linear output and LoRA update.
- **Autocast-safe:** Casts `x`, `w`, `A`, `B` to the actual output dtype returned by `F.linear` (handles `bf16` autocast over `fp32` base weights seamlessly).
- **Quantized base support:** When wrapping `bitsandbytes` `Linear4bit` or `Linear8bitLt`, delegates the frozen quantized matmul to the wrapped module while keeping the LoRA branch analytic.
- **Zero-overhead export:** `merge_to_linear()` folds `(scale * B @ A)` back into a plain `nn.Linear` for fast inference.

---

## 6. Fused LayerNorm (`fastsft/kernels/layernorm.py`)

Supports GPT-2 / OPT / Falcon / custom pre-LN models with optional bias:

$$
\mu = \frac{1}{N}\sum_{j=1}^{N} x_j, \quad
r = \frac{1}{\sqrt{\frac{1}{N}\sum_{j=1}^{N} (x_j - \mu)^2 + \varepsilon}}, \quad
\hat{x}_j = (x_j - \mu) r, \quad
y_j = \hat{x}_j w_j + b_j
$$

Saves only 1D `mean` and `rstd` per row (8 bytes/row) and uses a deterministic 2-stage reduction for `dw` and `db` without atomic contention.

---

## 7. Fused GeGLU (`fastsft/kernels/geglu.py`)

Supports Gemma / Gemma-2 / Gemma-3 and custom GeGLU architectures using the tanh GELU approximation:

$$
k = \sqrt{\frac{2}{\pi}}, \quad a = 0.044715, \quad t = \tanh\!\left(k(g + a g^3)\right), \quad
y = \frac{1}{2} g (1 + t) \cdot u
$$

Exposes the same explicit `fused_recompute` vs `fused_cache` vs `eager` tradeoff knob as `SwiGLU`. Measured on RTX 5050 (`4x1024x8960 bf16`): **`1.738 ms` vs `3.793 ms` eager (`2.18x` faster, `-13.7%` VRAM)**.

---

## 8. Fused FlashAttention-2 Varlen Packing (`fastsft/kernels/flash_varlen.py`)

Computes exact per-document attention over packed sequences described by `cu_seqlens` `(num_docs + 1,)` with:

- **Online softmax SRAM tiling:** never materializes the `(S, S)` attention matrix.
- **Per-document causal isolation:** token `m` in document `d` attends only to `n <= m` inside `[cu_seqlens[d], cu_seqlens[d+1])`.
- **Zero-atomic backward pass:**
  - `dQ` kernel parallelizes over `(M-tile, doc, q_head)`.
  - `dK/dV` kernel parallelizes over `(N-tile, doc, kv_head)` and loops over the GQA query-head group directly in registers.
- **RTX 5050 result (`2048` packed tokens, `4` docs, GQA `16/4`, `D=128 bf16`):** **`1.777 ms` (`76.1 MB`)** vs `2.151 ms` (`78.2 MB`) PyTorch per-doc SDPA loop (**`1.21x` faster**).

---

## 9. Fused Residual Add + RMSNorm (`fastsft/kernels/rmsnorm.py`)

Fuses `z = x + residual; y = RMSNorm(z, weight, eps)` into a single forward launch and a single backward launch (with optional upstream `dz` from the skip branch):

- **RTX 5050 result (`4x1024x4096 bf16`):** **`2.755 ms` (`289.3 MB`)** vs `4.114 ms` separate `add + fast_rmsnorm` (**`1.49x` faster**) and `15.064 ms` (`608.0 MB`) eager (**`5.47x` faster, `-52.4%` VRAM**).
