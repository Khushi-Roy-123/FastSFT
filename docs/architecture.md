# Architecture

`fastsft` is a **model-agnostic**, Triton-kernel-accelerated supervised fine-tuning (SFT) framework designed to run cleanly on any custom PyTorch decoder-only language model (`nn.Module`) or Hugging Face `PreTrainedModel`, while giving the trainer explicit control over the **speed vs VRAM tradeoff**.

## Design Principles

1. **Zero model lock-in:** No assumptions about Qwen, Llama, or Hugging Face `Trainer`. Any model implementing `forward(input_ids, ...)` works immediately; models exposing `forward_hidden(input_ids, attention_mask)` and `lm_head` unlock chunked Linear+Cross-Entropy automatically.
2. **Real low-level fused kernels (fwd + bwd):** Every bottleneck operator (RMSNorm, SwiGLU, RoPE, Cross-Entropy, Chunked Linear+CE, LoRA) is implemented as a custom `torch.autograd.Function` backed by Triton kernels on CUDA with exact analytical backward passes and automatic PyTorch fallbacks on CPU.
3. **Explicit tradeoff surface:** Rather than hardcoding one opinionated recipe, `TradeoffConfig` exposes every memory/compute knob individually plus four presets (`max_speed`, `balanced`, `low_vram`, `extreme_vram`).
4. **Measure before you train:** `estimate_memory()` and `recommend_profile()` model weights, gradients, optimizer states, activations, and logits memory analytically before allocating GPU tensors.

## System Flow

```mermaid
flowchart LR
    A["Custom nn.Module\nor HF PreTrainedModel"] --> B["ModelSpec\n(auto-detect or explicit)"]
    C["TradeoffConfig\n(preset or manual knobs)"] --> D["patch_model()"]
    B --> D
    D --> E["FastRMSNorm\nFastSwiGLUMLP\nFusedLoRALinear\nCheckpointedBlock"]
    E --> F["SFTTrainer"]
    G["CompletionOnlyCollator\n& SequencePacker"] --> F
    F --> H{"Hidden + lm_head\navailable?"}
    H -- Yes --> I["fast_linear_cross_entropy\n(never materializes full logits)"]
    H -- No --> J["fast_cross_entropy\n(online softmax, fused bwd)"]
    I --> K["Optimizer Step\n(fused AdamW / 8-bit / SGD)"]
    J --> K
```

## Module Boundaries

| Module | Responsibility |
|---|---|
| `fastsft/config.py` | `TradeoffConfig`, named presets (`PROFILES`), validation, `recommend_profile()` |
| `fastsft/memory.py` | Analytical GPU VRAM breakdown (`MemoryEstimate`, `estimate_memory()`) |
| `fastsft/kernels/rmsnorm.py` | Fused RMSNorm Triton fwd + bwd (deterministic 2-stage `dw` reduction) |
| `fastsft/kernels/swiglu.py` | Fused SwiGLU Triton fwd + bwd (`fused_recompute` vs `fused_cache`) |
| `fastsft/kernels/rope.py` | Fused GQA-aware RoPE Triton fwd + bwd (optional in-place rotation) |
| `fastsft/kernels/cross_entropy.py` | Fused online-softmax CE + chunked Linear+CE (optional logit softcapping) |
| `fastsft/kernels/lora.py` | Analytic-backward `FusedLoRALinear` (standard & `bitsandbytes` NF4/INT8) |
| `fastsft/models.py` | `ModelSpec`, recursive `patch_model()`, `CheckpointedBlock`, `merge_lora_weights()` |
| `fastsft/data.py` | `CompletionOnlyCollator` (safe when `pad_id == eos_id`), `SequencePacker` |
| `fastsft/trainer.py` | `TrainConfig`, `TrainResult`, model-agnostic `SFTTrainer` loop & checkpointing |

## Patching Lifecycle

When `patch_model(model, config, spec)` runs, it executes a single deterministic pass:

1. **RMSNorm replacement:** Any submodule whose class name contains `rmsnorm` (or matches `spec.rmsnorm_names`) is replaced by `FastRMSNorm`, preserving the exact `weight` parameter tensor and `eps` attribute.
2. **SwiGLU MLP replacement:** Any submodule exposing `(gate_proj, up_proj, down_proj)` (configurable via `ModelSpec`) is wrapped in `FastSwiGLUMLP`, dispatching to `fast_swiglu(..., mode=config.swiglu_mode)`. Recursion continues *inside* the wrapper so `gate_proj`, `up_proj`, and `down_proj` can also receive LoRA and/or quantization.
3. **Optional quantization + fused LoRA:** Target `nn.Linear` projections matching `spec.lora_target_suffixes` are optionally quantized to `nf4` or `int8` via `bitsandbytes`, then wrapped in `FusedLoRALinear`.
4. **Parameter freezing:** If `lora_r > 0`, all non-LoRA parameters have `requires_grad_(False)`.
5. **Activation checkpointing:** The decoder layer `ModuleList` (`layers`, `model.layers`, `transformer.h`, `blocks`, or `spec.layers_attr`) is wrapped selectively (`smart`: every `checkpoint_every_n` layers) or completely (`full`) using non-reentrant `torch.utils.checkpoint.checkpoint`.
6. **Optional compilation:** If `use_torch_compile=True`, the patched module is wrapped with `torch.compile(model)`.
7. **Auditability:** Returns a `PatchReport` listing exact counts of patched norms, MLPs, LoRA adapters, quantized layers, checkpointed blocks, and trainable parameter ratio.

## Extending `fastsft`

To add a new custom kernel (for example, GeGLU or fused QKV projection):

1. Add `fastsft/kernels/<op>.py` implementing a `torch.autograd.Function` with Triton kernels guarded by `can_use_triton(x, enabled=...)` and an exact PyTorch fallback.
2. Export it from `fastsft/kernels/__init__.py`.
3. Add a toggle field to `TradeoffConfig` in `fastsft/config.py`.
4. Wire the replacement rule inside `_patch_recursive()` in `fastsft/models.py`.
5. Add forward + backward numerical parity tests in `tests/test_kernels.py` covering both `fp32` and `bf16`.
