# Speed vs VRAM Tradeoffs

`fastsft` never hides memory/compute decisions behind magic defaults. Every lever is exposed in `TradeoffConfig` so the engineer training the model chooses the exact point on the Pareto frontier.

## Named Presets

| Knob | `max_speed` | `balanced` | `low_vram` | `extreme_vram` |
|---|---|---|---|---|
| `rmsnorm_kernel` | `True` | `True` | `True` | `True` |
| `swiglu_mode` | `fused_cache` | `fused_recompute` | `fused_recompute` | `fused_recompute` |
| `rope_kernel` / `rope_inplace` | `True` / `False` | `True` / `True` | `True` / `True` | `True` / `True` |
| `ce_mode` | `fused` | `linear_chunked` | `linear_chunked` | `linear_chunked` |
| `ce_chunk_size` | `2048` | `1024` | `512` | `256` |
| `ce_recompute_logits` | `False` | `True` | `True` | `True` |
| `gradient_checkpointing` | `none` | `smart` (every 2) | `full` | `full` |
| `quantization` | `none` | `none` | `nf4` | `nf4` |
| `optimizer` | `adamw_fused` | `adamw_fused` | `adamw_8bit` | `sgd` |
| `mixed_precision` | `bf16` | `bf16` | `bf16` | `bf16` |
| `lora_r` / `lora_alpha` | `16` / `32` | `16` / `32` | `16` / `32` | `8` / `16` |
| `pack_sequences` | `True` | `True` | `True` | `False` |

## Customizing Individual Knobs

```python
from fastsft import get_profile

# Start from balanced, tune chunk size and checkpoint frequency for your GPU
cfg = get_profile(
    "balanced",
    ce_chunk_size=512,
    checkpoint_every_n=2,
    swiglu_mode="fused_cache",   # trade ~15% MLP activation VRAM for slightly faster backward
    lora_r=32,
    lora_alpha=64,
)
```

## Choosing Automatically from a VRAM Budget

```python
from fastsft import estimate_memory, recommend_profile

cfg = recommend_profile(
    total_params=1_500_000_000,
    hidden_size=1536,
    num_layers=28,
    vocab_size=151936,
    seq_len=2048,
    batch_size=4,
    vram_budget_gb=8.0,
    lora_r=16,
)
print("Recommended:", cfg.name)
print(estimate_memory(
    total_params=1_500_000_000,
    hidden_size=1536,
    num_layers=28,
    vocab_size=151936,
    seq_len=2048,
    batch_size=4,
    config=cfg,
).summary())
```

## Memory Accounting Intuition

Peak training memory breaks into five terms:

$$
M_{\text{peak}} = M_{\text{weights}} + M_{\text{grads}} + M_{\text{optim}} + M_{\text{acts}} + M_{\text{logits}}
$$

| Lever | Term reduced | Approximate cost |
|---|---|---|
| `quantization="nf4"` | $M_{\text{weights}}$ (`2.0 -> 0.56` bytes/param) | Dequant overhead in matmuls |
| `lora_r > 0` | $M_{\text{grads}}, M_{\text{optim}}$ (only ~1-2% params) | Restricted low-rank update |
| `optimizer="adamw_8bit"` | $M_{\text{optim}}$ (`8 -> 2` bytes/trainable param) | Minor quantization noise in moments |
| `gradient_checkpointing="smart"` / `"full"` | $M_{\text{acts}}$ (linear -> sublinear in layers) | ~15% (`smart`) to ~33% (`full`) recompute |
| `swiglu_mode="fused_recompute"` | $M_{\text{acts}}$ (drops `silu(gate)` buffer) | Minimal (elementwise register recompute) |
| `ce_mode="linear_chunked"` | $M_{\text{logits}}$ (drops full `(B*T, V)` tensor) | Small chunk loop overhead (often *faster* due to L2 cache locality!) |

## Practical Starting Points by GPU Size

- **8 GB VRAM (RTX 4060 / 5050 Laptop):** `low_vram` (`ce_chunk_size=256` or `512`, `quantization="nf4"`, `gradient_checkpointing="full"`). For `< 1B` custom models, `balanced` fits easily.
- **16 to 24 GB VRAM (RTX 4090 / A10G):** `balanced` for 1B to 7B LoRA, `low_vram` for 7B to 14B QLoRA.
- **80 GB VRAM (A100 / H100):** `max_speed` with `ce_mode="linear_chunked"` and `ce_recompute_logits=False` (keeps L2 cache hot and avoids OOM at long sequences / huge vocabs).
